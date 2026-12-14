package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

type hfConfig struct {
	Quant struct {
		Method   string `json:"quant_method"`
		Codebook string `json:"codebook"`
	} `json:"quantization_config"`
	Text struct {
		HiddenSize      int64   `json:"hidden_size"`
		MoeIntermediate int64   `json:"moe_intermediate_size"`
		NumLayers       int64   `json:"num_hidden_layers"`
		NRoutedExperts  int64   `json:"n_routed_experts"`
		NumExpPerTok    int64   `json:"num_experts_per_tok"`
		SwigluLimit     float32 `json:"swiglu_limit"`
	} `json:"text_config"`
}

type hfIndex struct {
	WeightMap map[string]string `json:"weight_map"`
}

type stTensor struct {
	Dtype   string   `json:"dtype"`
	Shape   []int64  `json:"shape"`
	Offsets [2]int64 `json:"data_offsets"`
}

type shardInfo struct {
	path      string
	fd        int
	dataStart int64
	tensors   map[string]stTensor
}

type packHeader struct {
	Magic       [8]byte
	Version     uint32
	Codebook    uint32
	NLayers     int64
	NExperts    int64
	NEmbd       int64
	NFf         int64
	TopK        int64
	SwigluLimit float32
	Reserved    uint32
	TableOff    uint64
	DataOff     uint64
}

type packEntry struct {
	Off   uint64
	Bytes uint32
	KGate uint8
	KUp   uint8
	KDown uint8
	Flags uint8
}

type tensorSpan struct {
	fd    int
	off   int64
	bytes int64
}

type copyJob struct {
	layer, expert int64
	dstOff        int64
	blobBytes     int64
	paddedBytes   int64
	src           [3][3]tensorSpan
	dst           [3][3]int64
}

func align256(n int64) int64  { return (n + 255) &^ 255 }
func align4096(n int64) int64 { return (n + 4095) &^ 4095 }

func preadFull(fd int, buf []byte, off int64) error {
	for len(buf) > 0 {
		n, err := syscall.Pread(fd, buf, off)
		if err != nil {
			if err == syscall.EINTR {
				continue
			}
			return err
		}
		if n == 0 {
			return fmt.Errorf("unexpected EOF at offset %d", off)
		}
		buf = buf[n:]
		off += int64(n)
	}
	return nil
}

func pwriteFull(fd int, buf []byte, off int64) error {
	for len(buf) > 0 {
		n, err := syscall.Pwrite(fd, buf, off)
		if err != nil {
			if err == syscall.EINTR {
				continue
			}
			return err
		}
		buf = buf[n:]
		off += int64(n)
	}
	return nil
}

func openShard(path string) (*shardInfo, error) {
	fd, err := syscall.Open(path, syscall.O_RDONLY, 0)
	if err != nil {
		return nil, err
	}
	var lenBuf [8]byte
	if err := preadFull(fd, lenBuf[:], 0); err != nil {
		syscall.Close(fd)
		return nil, err
	}
	hdrLen := int64(binary.LittleEndian.Uint64(lenBuf[:]))
	if hdrLen <= 0 || hdrLen > 256<<20 {
		syscall.Close(fd)
		return nil, fmt.Errorf("%s: invalid safetensors header length %d", path, hdrLen)
	}
	hdrBuf := make([]byte, hdrLen)
	if err := preadFull(fd, hdrBuf, 8); err != nil {
		syscall.Close(fd)
		return nil, err
	}
	raw := make(map[string]json.RawMessage)
	if err := json.Unmarshal(hdrBuf, &raw); err != nil {
		syscall.Close(fd)
		return nil, fmt.Errorf("%s: parse header: %w", path, err)
	}
	tensors := make(map[string]stTensor, len(raw))
	for k, v := range raw {
		if k == "__metadata__" {
			continue
		}
		var t stTensor
		if err := json.Unmarshal(v, &t); err != nil {
			syscall.Close(fd)
			return nil, fmt.Errorf("%s: tensor %s: %w", path, k, err)
		}
		tensors[k] = t
	}
	return &shardInfo{
		path:      path,
		fd:        fd,
		dataStart: 8 + hdrLen,
		tensors:   tensors,
	}, nil
}

func main() {
	inDir := flag.String("in", "", "EXL3 HuggingFace model directory")
	outPath := flag.String("out", "", "Output .exl3e packed experts file")
	workers := flag.Int("workers", 16, "Parallel worker goroutines")
	flag.Parse()

	if *inDir == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: pack_exl3_experts -in <hf-dir> -out <experts.exl3e> [-workers 16]")
		os.Exit(2)
	}

	t0 := time.Now()
	cfgBytes, err := os.ReadFile(filepath.Join(*inDir, "config.json"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "read config.json: %v\n", err)
		os.Exit(1)
	}
	var cfg hfConfig
	if err := json.Unmarshal(cfgBytes, &cfg); err != nil {
		fmt.Fprintf(os.Stderr, "parse config.json: %v\n", err)
		os.Exit(1)
	}
	if cfg.Quant.Method != "exl3" || cfg.Quant.Codebook != "mul1" {
		fmt.Fprintf(os.Stderr, "unsupported quantization_config: method=%q codebook=%q\n", cfg.Quant.Method, cfg.Quant.Codebook)
		os.Exit(1)
	}
	nl := cfg.Text.NumLayers
	ne := cfg.Text.NRoutedExperts
	nEmbd := cfg.Text.HiddenSize
	nFf := cfg.Text.MoeIntermediate
	topK := cfg.Text.NumExpPerTok
	lim := cfg.Text.SwigluLimit
	if nl <= 0 || ne <= 0 || nEmbd <= 0 || nFf <= 0 || nEmbd%128 != 0 || nFf%128 != 0 || topK <= 0 {
		fmt.Fprintf(os.Stderr, "invalid geometry: nl=%d ne=%d embd=%d ff=%d topk=%d\n", nl, ne, nEmbd, nFf, topK)
		os.Exit(1)
	}

	idxBytes, err := os.ReadFile(filepath.Join(*inDir, "model.safetensors.index.json"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "read model.safetensors.index.json: %v\n", err)
		os.Exit(1)
	}
	var idx hfIndex
	if err := json.Unmarshal(idxBytes, &idx); err != nil {
		fmt.Fprintf(os.Stderr, "parse index: %v\n", err)
		os.Exit(1)
	}

	shardNames := make(map[string]struct{})
	for l := int64(0); l < nl; l++ {
		for e := int64(0); e < ne; e++ {
			for _, p := range []string{"w1", "w3", "w2"} {
				for _, q := range []string{"trellis", "suh", "svh", "mul1"} {
					key := fmt.Sprintf("layers.%d.ffn.experts.%d.%s.%s", l, e, p, q)
					sn, ok := idx.WeightMap[key]
					if !ok {
						fmt.Fprintf(os.Stderr, "missing key in index: %s\n", key)
						os.Exit(1)
					}
					shardNames[sn] = struct{}{}
				}
			}
		}
	}

	shards := make(map[string]*shardInfo, len(shardNames))
	names := make([]string, 0, len(shardNames))
	for sn := range shardNames {
		names = append(names, sn)
	}
	sort.Strings(names)
	for _, sn := range names {
		si, err := openShard(filepath.Join(*inDir, sn))
		if err != nil {
			fmt.Fprintf(os.Stderr, "open shard %s: %v\n", sn, err)
			os.Exit(1)
		}
		defer syscall.Close(si.fd)
		shards[sn] = si
	}

	total := int(nl * ne)
	tableOff := int64(4096)
	dataOff := align4096(tableOff + int64(total)*16)
	entries := make([]packEntry, total)
	jobs := make([]copyJob, total)
	classCount := make(map[[3]uint8]int)

	parts := [3]string{"w1", "w3", "w2"}
	ks := [3]int64{nEmbd, nEmbd, nFf}
	ns := [3]int64{nFf, nFf, nEmbd}

	curOff := dataOff
	for l := int64(0); l < nl; l++ {
		for e := int64(0); e < ne; e++ {
			id := int(l*ne + e)
			var j copyJob
			j.layer = l
			j.expert = e
			j.dstOff = curOff
			var k2Bit [3]uint8
			var blobOff int64
			for r := 0; r < 3; r++ {
				prefix := fmt.Sprintf("layers.%d.ffn.experts.%d.%s.", l, e, parts[r])
				trKey := prefix + "trellis"
				suhKey := prefix + "suh"
				svhKey := prefix + "svh"
				mulKey := prefix + "mul1"

				siMul := shards[idx.WeightMap[mulKey]]
				if _, ok := siMul.tensors[mulKey]; !ok {
					fmt.Fprintf(os.Stderr, "missing mul1 tensor %s\n", mulKey)
					os.Exit(1)
				}
				siTr := shards[idx.WeightMap[trKey]]
				tr, ok := siTr.tensors[trKey]
				if !ok || tr.Dtype != "I16" || len(tr.Shape) != 3 ||
					tr.Shape[0] != ks[r]/16 || tr.Shape[1] != ns[r]/16 || tr.Shape[2]%8 != 0 {
					fmt.Fprintf(os.Stderr, "bad trellis tensor %s: %+v\n", trKey, tr)
					os.Exit(1)
				}
				k2 := tr.Shape[2] / 8
				if k2 < 2 || k2 > 16 || ((k2&1) != 0 && k2 != 5) {
					fmt.Fprintf(os.Stderr, "unsupported k2=%d at %s\n", k2, trKey)
					os.Exit(1)
				}
				trBytes := (ks[r] / 16) * (ns[r] / 16) * 16 * k2
				if tr.Offsets[1]-tr.Offsets[0] != trBytes {
					fmt.Fprintf(os.Stderr, "trellis byte mismatch at %s\n", trKey)
					os.Exit(1)
				}
				siSuh := shards[idx.WeightMap[suhKey]]
				suh, ok := siSuh.tensors[suhKey]
				if !ok || suh.Dtype != "F16" || suh.Offsets[1]-suh.Offsets[0] != ks[r]*2 {
					fmt.Fprintf(os.Stderr, "bad suh tensor %s: %+v\n", suhKey, suh)
					os.Exit(1)
				}
				siSvh := shards[idx.WeightMap[svhKey]]
				svh, ok := siSvh.tensors[svhKey]
				if !ok || svh.Dtype != "F16" || svh.Offsets[1]-svh.Offsets[0] != ns[r]*2 {
					fmt.Fprintf(os.Stderr, "bad svh tensor %s: %+v\n", svhKey, svh)
					os.Exit(1)
				}

				k2Bit[r] = uint8(k2)
				j.src[r][0] = tensorSpan{fd: siTr.fd, off: siTr.dataStart + tr.Offsets[0], bytes: trBytes}
				j.src[r][1] = tensorSpan{fd: siSuh.fd, off: siSuh.dataStart + suh.Offsets[0], bytes: ks[r] * 2}
				j.src[r][2] = tensorSpan{fd: siSvh.fd, off: siSvh.dataStart + svh.Offsets[0], bytes: ns[r] * 2}

				j.dst[r][0] = blobOff
				blobOff += align256(trBytes)
				j.dst[r][1] = blobOff
				blobOff += align256(ks[r] * 2)
				j.dst[r][2] = blobOff
				blobOff += align256(ns[r] * 2)
			}
			if k2Bit[0] != k2Bit[1] {
				fmt.Fprintf(os.Stderr, "gate k2 %d != up k2 %d at L%d E%d\n", k2Bit[0], k2Bit[1], l, e)
				os.Exit(1)
			}
			j.blobBytes = blobOff
			j.paddedBytes = align4096(blobOff)
			hasOdd := ((k2Bit[0] | k2Bit[1] | k2Bit[2]) & 1) != 0
			var eFlags uint8
			ek0, ek1, ek2 := k2Bit[0]/2, k2Bit[1]/2, k2Bit[2]/2
			if hasOdd {
				eFlags = 1
				ek0, ek1, ek2 = k2Bit[0], k2Bit[1], k2Bit[2]
			}
			entries[id] = packEntry{
				Off:   uint64(curOff),
				Bytes: uint32(blobOff),
				KGate: ek0,
				KUp:   ek1,
				KDown: ek2,
				Flags: eFlags,
			}
			jobs[id] = j
			classCount[k2Bit]++
			curOff += j.paddedBytes
		}
	}

	fmt.Printf("Validated %d experts across %d shards -> %.2f GiB packed\n",
		total, len(shards), float64(curOff)/(1024*1024*1024))
	for k, c := range classCount {
		fmt.Printf("  class bpw=%.1f/%.1f/%.1f: %d experts\n", float64(k[0])*0.5, float64(k[1])*0.5, float64(k[2])*0.5, c)
	}

	tmpPath := *outPath + ".tmp"
	outFd, err := syscall.Open(tmpPath, syscall.O_CREAT|syscall.O_RDWR|syscall.O_TRUNC, 0644)
	if err != nil {
		fmt.Fprintf(os.Stderr, "create %s: %v\n", tmpPath, err)
		os.Exit(1)
	}
	if err := syscall.Ftruncate(outFd, curOff); err != nil {
		syscall.Close(outFd)
		fmt.Fprintf(os.Stderr, "ftruncate %s: %v\n", tmpPath, err)
		os.Exit(1)
	}

	hdr := packHeader{
		Magic:       [8]byte{'X', 'O', 'L', '3', 'E', 'X', 'P', '1'},
		Version:     1,
		Codebook:    2,
		NLayers:     nl,
		NExperts:    ne,
		NEmbd:       nEmbd,
		NFf:         nFf,
		TopK:        topK,
		SwigluLimit: lim,
		TableOff:    uint64(tableOff),
		DataOff:     uint64(dataOff),
	}
	hdrPage := make([]byte, 4096)
	copy(hdrPage[0:8], hdr.Magic[:])
	binary.LittleEndian.PutUint32(hdrPage[8:12], hdr.Version)
	binary.LittleEndian.PutUint32(hdrPage[12:16], hdr.Codebook)
	binary.LittleEndian.PutUint64(hdrPage[16:24], uint64(hdr.NLayers))
	binary.LittleEndian.PutUint64(hdrPage[24:32], uint64(hdr.NExperts))
	binary.LittleEndian.PutUint64(hdrPage[32:40], uint64(hdr.NEmbd))
	binary.LittleEndian.PutUint64(hdrPage[40:48], uint64(hdr.NFf))
	binary.LittleEndian.PutUint64(hdrPage[48:56], uint64(hdr.TopK))
	binary.LittleEndian.PutUint32(hdrPage[56:60], math.Float32bits(hdr.SwigluLimit))
	binary.LittleEndian.PutUint32(hdrPage[60:64], 0)
	binary.LittleEndian.PutUint64(hdrPage[64:72], hdr.TableOff)
	binary.LittleEndian.PutUint64(hdrPage[72:80], hdr.DataOff)
	if err := pwriteFull(outFd, hdrPage, 0); err != nil {
		fmt.Fprintf(os.Stderr, "write header: %v\n", err)
		os.Exit(1)
	}

	tabBuf := make([]byte, align4096(int64(total)*16))
	for i, e := range entries {
		off := i * 16
		binary.LittleEndian.PutUint64(tabBuf[off:off+8], e.Off)
		binary.LittleEndian.PutUint32(tabBuf[off+8:off+12], e.Bytes)
		tabBuf[off+12] = e.KGate
		tabBuf[off+13] = e.KUp
		tabBuf[off+14] = e.KDown
		tabBuf[off+15] = e.Flags
	}
	if err := pwriteFull(outFd, tabBuf, tableOff); err != nil {
		fmt.Fprintf(os.Stderr, "write table: %v\n", err)
		os.Exit(1)
	}

	var maxPad int64
	for _, j := range jobs {
		if j.paddedBytes > maxPad {
			maxPad = j.paddedBytes
		}
	}

	var nextIdx atomic.Int64
	var doneCount atomic.Int64
	var firstErr atomic.Value
	var wg sync.WaitGroup
	nw := *workers
	if nw < 1 {
		nw = 1
	}

	for w := 0; w < nw; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, maxPad)
			for {
				if firstErr.Load() != nil {
					return
				}
				idx := int(nextIdx.Add(1) - 1)
				if idx >= total {
					return
				}
				j := jobs[idx]
				b := buf[:j.paddedBytes]
				clear(b[j.blobBytes:])
				for r := 0; r < 3; r++ {
					for q := 0; q < 3; q++ {
						sp := j.src[r][q]
						if err := preadFull(sp.fd, b[j.dst[r][q]:j.dst[r][q]+sp.bytes], sp.off); err != nil {
							firstErr.CompareAndSwap(nil, fmt.Errorf("L%d E%d r%d q%d read: %w", j.layer, j.expert, r, q, err))
							return
						}
					}
				}
				if err := pwriteFull(outFd, b, j.dstOff); err != nil {
					firstErr.CompareAndSwap(nil, fmt.Errorf("L%d E%d write: %w", j.layer, j.expert, err))
					return
				}
				d := doneCount.Add(1)
				if d%2000 == 0 || d == int64(total) {
					el := time.Since(t0).Seconds()
					gb := float64(d) * float64(curOff) / float64(total) / (1024 * 1024 * 1024)
					fmt.Printf("  packed %d/%d experts (%.1f GiB, %.2f GiB/s)\n", d, total, gb, gb/el)
				}
			}
		}()
	}
	wg.Wait()
	if v := firstErr.Load(); v != nil {
		syscall.Close(outFd)
		os.Remove(tmpPath)
		fmt.Fprintf(os.Stderr, "pack failed: %v\n", v)
		os.Exit(1)
	}
	if err := syscall.Fsync(outFd); err != nil {
		syscall.Close(outFd)
		fmt.Fprintf(os.Stderr, "fsync: %v\n", err)
		os.Exit(1)
	}
	syscall.Close(outFd)
	if err := os.Rename(tmpPath, *outPath); err != nil {
		fmt.Fprintf(os.Stderr, "rename: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Done in %.1f s: %s\n", time.Since(t0).Seconds(), *outPath)
}

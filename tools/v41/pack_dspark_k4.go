package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"syscall"
)

type hfIndex struct {
	WeightMap map[string]string `json:"weight_map"`
}

type stTensor struct {
	Dtype   string   `json:"dtype"`
	Shape   []int64  `json:"shape"`
	Offsets [2]int64 `json:"data_offsets"`
}

type shardFile struct {
	fd        int
	dataStart int64
	tensors   map[string]stTensor
}

func align256(n uint64) uint64 { return (n + 255) &^ 255 }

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
			return fmt.Errorf("unexpected EOF at %d", off)
		}
		buf = buf[n:]
		off += int64(n)
	}
	return nil
}

func openShard(path string) (*shardFile, error) {
	fd, err := syscall.Open(path, syscall.O_RDONLY, 0)
	if err != nil {
		return nil, err
	}
	var lb [8]byte
	if err := preadFull(fd, lb[:], 0); err != nil {
		syscall.Close(fd)
		return nil, err
	}
	hlen := int64(binary.LittleEndian.Uint64(lb[:]))
	hb := make([]byte, hlen)
	if err := preadFull(fd, hb, 8); err != nil {
		syscall.Close(fd)
		return nil, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hb, &raw); err != nil {
		syscall.Close(fd)
		return nil, err
	}
	tm := make(map[string]stTensor, len(raw))
	for k, v := range raw {
		if k == "__metadata__" {
			continue
		}
		var t stTensor
		if err := json.Unmarshal(v, &t); err != nil {
			syscall.Close(fd)
			return nil, err
		}
		tm[k] = t
	}
	return &shardFile{fd: fd, dataStart: 8 + hlen, tensors: tm}, nil
}

func f16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := int((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		v := float32(math.Ldexp(float64(mant), -24))
		if sign != 0 {
			return -v
		}
		return v
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	}
	return math.Float32frombits(sign | (uint32(exp-15+127) << 23) | (mant << 13))
}

func main() {
	inDir := flag.String("in", "", "EXL3 safetensors directory")
	outPath := flag.String("out", "", "Output dspark.exl3 path")
	flag.Parse()
	if *inDir == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: pack_dspark_k4 -in DIR -out FILE")
		os.Exit(2)
	}

	idxBytes, err := os.ReadFile(filepath.Join(*inDir, "model.safetensors.index.json"))
	if err != nil {
		panic(err)
	}
	var idx hfIndex
	if err := json.Unmarshal(idxBytes, &idx); err != nil {
		panic(err)
	}

	shards := make(map[string]*shardFile)
	getTensor := func(name string) ([]byte, stTensor) {
		sfName, ok := idx.WeightMap[name]
		if !ok {
			panic("missing tensor " + name)
		}
		sf, ok := shards[sfName]
		if !ok {
			var err error
			sf, err = openShard(filepath.Join(*inDir, sfName))
			if err != nil {
				panic(err)
			}
			shards[sfName] = sf
		}
		t, ok := sf.tensors[name]
		if !ok {
			panic("tensor missing in shard: " + name)
		}
		sz := t.Offsets[1] - t.Offsets[0]
		buf := make([]byte, sz)
		if err := preadFull(sf.fd, buf, sf.dataStart+t.Offsets[0]); err != nil {
			panic(err)
		}
		return buf, t
	}
	defer func() {
		for _, sf := range shards {
			syscall.Close(sf.fd)
		}
	}()

	const (
		nBlocks  = 3
		nExperts = 128
		nEmbd    = 5120
		nFf      = 2304
	)

	gateW := make([]byte, nBlocks*nExperts*nEmbd*2)
	gateB := make([]byte, nBlocks*nExperts*4)
	for b := 0; b < nBlocks; b++ {
		wb, wt := getTensor(fmt.Sprintf("mtp.%d.ffn.gate.weight", b))
		if wt.Dtype != "F16" || len(wb) != nExperts*nEmbd*2 {
			panic(fmt.Sprintf("unexpected gate.weight %s %d", wt.Dtype, len(wb)))
		}
		copy(gateW[b*nExperts*nEmbd*2:], wb)

		bb, bt := getTensor(fmt.Sprintf("mtp.%d.ffn.gate.bias", b))
		switch bt.Dtype {
		case "F32":
			copy(gateB[b*nExperts*4:], bb)
		case "F16":
			for e := 0; e < nExperts; e++ {
				h := binary.LittleEndian.Uint16(bb[e*2:])
				binary.LittleEndian.PutUint32(gateB[(b*nExperts+e)*4:], math.Float32bits(f16ToF32(h)))
			}
		default:
			panic("unexpected gate.bias dtype " + bt.Dtype)
		}
	}

	type entry struct {
		relOff uint64
		bytes  uint32
		k2Gate uint16
		k2Up   uint16
		k2Down uint16
		flags  uint16
	}
	entries := make([]entry, nBlocks*nExperts)

	out, err := os.Create(*outPath)
	if err != nil {
		panic(err)
	}
	defer out.Close()

	const hdrSize = 72
	gateWOff := align256(hdrSize)
	gateBOff := align256(gateWOff + uint64(len(gateW)))
	tableOff := align256(gateBOff + uint64(len(gateB)))
	dataOff := align256(tableOff + uint64(len(entries)*24))

	if _, err := out.WriteAt(gateW, int64(gateWOff)); err != nil {
		panic(err)
	}
	if _, err := out.WriteAt(gateB, int64(gateBOff)); err != nil {
		panic(err)
	}

	roles := [3]struct {
		suffix string
		k, n   int
	}{
		{"w1", nEmbd, nFf},
		{"w3", nEmbd, nFf},
		{"w2", nFf, nEmbd},
	}

	var curRel uint64
	for b := 0; b < nBlocks; b++ {
		for e := 0; e < nExperts; e++ {
			var blob []byte
			var k2s [3]uint16
			for r, rl := range roles {
				prefix := fmt.Sprintf("mtp.%d.ffn.experts.%d.%s", b, e, rl.suffix)
				suh, _ := getTensor(prefix + ".suh")
				svh, _ := getTensor(prefix + ".svh")
				tr, trT := getTensor(prefix + ".trellis")
				k2 := uint16(trT.Shape[2] / 8)
				k2s[r] = k2
				rawLen := 16 + len(suh) + len(svh) + len(tr)
				recLen := int(align256(uint64(rawLen)))
				rec := make([]byte, recLen)
				copy(rec[0:4], "EXL3")
				binary.LittleEndian.PutUint16(rec[4:6], k2)
				binary.LittleEndian.PutUint16(rec[6:8], 2)
				binary.LittleEndian.PutUint32(rec[8:12], uint32(rl.k))
				binary.LittleEndian.PutUint32(rec[12:16], uint32(rl.n))
				off := 16
				copy(rec[off:], suh)
				off += len(suh)
				copy(rec[off:], svh)
				off += len(svh)
				copy(rec[off:], tr)
				blob = append(blob, rec...)
			}
			if _, err := out.WriteAt(blob, int64(dataOff+curRel)); err != nil {
				panic(err)
			}
			entries[b*nExperts+e] = entry{
				relOff: curRel,
				bytes:  uint32(len(blob)),
				k2Gate: k2s[0],
				k2Up:   k2s[1],
				k2Down: k2s[2],
			}
			curRel += uint64(len(blob))
		}
		fmt.Printf("packed mtp.%d (%d experts, %.2f GiB cumulative)\n", b, nExperts, float64(curRel)/1073741824.0)
	}

	tabBuf := make([]byte, len(entries)*24)
	for i, en := range entries {
		p := tabBuf[i*24:]
		binary.LittleEndian.PutUint64(p[0:8], en.relOff)
		binary.LittleEndian.PutUint32(p[8:12], en.bytes)
		binary.LittleEndian.PutUint16(p[12:14], en.k2Gate)
		binary.LittleEndian.PutUint16(p[14:16], en.k2Up)
		binary.LittleEndian.PutUint16(p[16:18], en.k2Down)
		binary.LittleEndian.PutUint16(p[18:20], en.flags)
	}
	if _, err := out.WriteAt(tabBuf, int64(tableOff)); err != nil {
		panic(err)
	}

	hdr := make([]byte, hdrSize)
	copy(hdr[0:8], "XOL3DSP1")
	binary.LittleEndian.PutUint32(hdr[8:12], 1)
	binary.LittleEndian.PutUint32(hdr[12:16], nBlocks)
	binary.LittleEndian.PutUint32(hdr[16:20], nExperts)
	binary.LittleEndian.PutUint32(hdr[20:24], nEmbd)
	binary.LittleEndian.PutUint32(hdr[24:28], nFf)
	binary.LittleEndian.PutUint32(hdr[28:32], math.Float32bits(7.0))
	binary.LittleEndian.PutUint64(hdr[32:40], gateWOff)
	binary.LittleEndian.PutUint64(hdr[40:48], gateBOff)
	binary.LittleEndian.PutUint64(hdr[48:56], tableOff)
	binary.LittleEndian.PutUint64(hdr[56:64], dataOff)
	binary.LittleEndian.PutUint64(hdr[64:72], curRel)
	if _, err := out.WriteAt(hdr, 0); err != nil {
		panic(err)
	}
	fmt.Printf("done: %s (%.3f GiB data)\n", *outPath, float64(curRel)/1073741824.0)
}

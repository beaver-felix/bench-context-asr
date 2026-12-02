package iox_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"bench-context-asr/internal/iox"
)

func buildSyntheticWav(sampleRate uint32, numChannels, bitsPerSample uint16, numSamples int, extraJunk []byte) []byte {
	byteRate := sampleRate * uint32(numChannels) * uint32(bitsPerSample/8)
	blockAlign := numChannels * (bitsPerSample / 8)
	dataSize := uint32(numSamples) * uint32(blockAlign)

	var body bytes.Buffer
	body.WriteString("WAVE")

	// fmt chunk
	body.WriteString("fmt ")
	_ = binary.Write(&body, binary.LittleEndian, uint32(16))
	_ = binary.Write(&body, binary.LittleEndian, uint16(1)) // PCM
	_ = binary.Write(&body, binary.LittleEndian, numChannels)
	_ = binary.Write(&body, binary.LittleEndian, sampleRate)
	_ = binary.Write(&body, binary.LittleEndian, byteRate)
	_ = binary.Write(&body, binary.LittleEndian, blockAlign)
	_ = binary.Write(&body, binary.LittleEndian, bitsPerSample)

	// optional JUNK chunk with odd length to verify RIFF word-alignment padding
	if len(extraJunk) > 0 {
		body.WriteString("JUNK")
		_ = binary.Write(&body, binary.LittleEndian, uint32(len(extraJunk)))
		body.Write(extraJunk)
		if len(extraJunk)%2 == 1 {
			body.WriteByte(0)
		}
	}

	// data chunk
	body.WriteString("data")
	_ = binary.Write(&body, binary.LittleEndian, dataSize)
	body.Write(make([]byte, dataSize))

	var out bytes.Buffer
	out.WriteString("RIFF")
	_ = binary.Write(&out, binary.LittleEndian, uint32(body.Len()))
	out.Write(body.Bytes())
	return out.Bytes()
}

func TestGetWavDurationWithOddMetadataChunk(t *testing.T) {
	dir := t.TempDir()
	wavPath := filepath.Join(dir, "sample.wav")
	// 16kHz mono 16-bit, 24000 samples = 1.500s, plus 5-byte odd JUNK chunk
	raw := buildSyntheticWav(16000, 1, 16, 24000, []byte("hello"))
	if err := os.WriteFile(wavPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	dur, err := iox.GetWavDuration(wavPath)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(dur-1.5) > 1e-6 {
		t.Fatalf("expected 1.5s, got %.6f", dur)
	}
}

func TestResolveWavPathAndChangeWavPathAndJSONToText(t *testing.T) {
	dir := t.TempDir()
	audioRoot := filepath.Join(dir, "aishell")
	actualWav := filepath.Join(audioRoot, "data_aishell", "wav", "test", "S0764", "BAC009S0764W0121.wav")
	if err := os.MkdirAll(filepath.Dir(actualWav), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(actualWav, buildSyntheticWav(16000, 1, 16, 16000, nil), 0o644); err != nil {
		t.Fatal(err)
	}

	rawWav := "/old/server/root/data_aishell/wav/test/S0764/BAC009S0764W0121.wav"
	resolved := iox.ResolveWavPath(rawWav, audioRoot)
	if resolved != actualWav {
		t.Fatalf("ResolveWavPath got %q, want %q", resolved, actualWav)
	}

	// ChangeWavPathInPlace + JSONToText
	dsPath := filepath.Join(dir, "ds.json")
	line := `{"key":"BAC009S0764W0121","wav":"` + rawWav + `","txt":"北京欢迎你","ne_lst":[["GPE",0,1]]}` + "\n"
	if err := os.WriteFile(dsPath, []byte(line), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := iox.ChangeWavPathInPlace(dsPath, audioRoot); err != nil {
		t.Fatal(err)
	}
	items, err := iox.LoadDatasetJSONL(dsPath)
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 1 || items[0].Wav != actualWav {
		t.Fatalf("ChangeWavPathInPlace got %+v, want wav=%q", items, actualWav)
	}

	txtPath := filepath.Join(dir, "out.text")
	if err := iox.JSONToText(dsPath, txtPath); err != nil {
		t.Fatal(err)
	}
	preds, err := iox.LoadASRFile(txtPath)
	if err != nil {
		t.Fatal(err)
	}
	if preds["BAC009S0764W0121"] != "北京欢迎你" {
		t.Fatalf("JSONToText mismatch: %+v", preds)
	}
}

func TestCheckpointAndSummarizeRun(t *testing.T) {
	outDir := t.TempDir()
	ckpt := filepath.Join(outDir, "utterance_timings.jsonl")
	d1, d2 := 100.0, 200.0
	recs := []iox.UtteranceRecord{
		{Key: "k1", Text: "你好", AudioSec: 2.0, ProcSec: 0.2, DelayMs: &d1},
		{Key: "k2", Text: "世界", AudioSec: 3.0, ProcSec: 0.3, DelayMs: &d2},
	}
	for _, r := range recs {
		if err := iox.AppendCheckpointJSONL(ckpt, r); err != nil {
			t.Fatal(err)
		}
	}
	loaded, err := iox.LoadCheckpointJSONL(ckpt)
	if err != nil {
		t.Fatal(err)
	}
	items := []iox.DatasetItem{
		{Key: "k1", Txt: "你好"},
		{Key: "k2", Txt: "世界"},
	}
	summary, err := iox.SummarizeAndSaveRun(outDir, "TestModel", "online", map[string]any{"ok": true}, items, loaded)
	if err != nil {
		t.Fatal(err)
	}
	if summary.NumUtterances != 2 || math.Abs(summary.RTF-0.1) > 1e-6 || summary.DelayMs == nil || *summary.DelayMs != 150.0 {
		t.Fatalf("unexpected TimingSummary: %+v", summary)
	}
	asrPreds, err := iox.LoadASRFile(filepath.Join(outDir, "pred.asr"))
	if err != nil {
		t.Fatal(err)
	}
	if asrPreds["k1"] != "你好" || asrPreds["k2"] != "世界" {
		t.Fatalf("unexpected pred.asr contents: %+v", asrPreds)
	}
}

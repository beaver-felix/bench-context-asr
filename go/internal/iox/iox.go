package iox

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// NESpan represents one annotated named entity span `[type, start_char, end_char]` (inclusive).
type NESpan struct {
	Type  string
	Start int
	End   int
}

func (n *NESpan) UnmarshalJSON(data []byte) error {
	var raw []json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	if len(raw) < 3 {
		return fmt.Errorf("invalid ne_lst entry (need 3 elements): %s", string(data))
	}
	if err := json.Unmarshal(raw[0], &n.Type); err != nil {
		return fmt.Errorf("ne_lst type: %w", err)
	}
	if err := json.Unmarshal(raw[1], &n.Start); err != nil {
		return fmt.Errorf("ne_lst start: %w", err)
	}
	if err := json.Unmarshal(raw[2], &n.End); err != nil {
		return fmt.Errorf("ne_lst end: %w", err)
	}
	return nil
}

// DatasetItem matches one JSONL row in AISHELL `test-ne.json` / `test_addne.json`.
type DatasetItem struct {
	Key   string   `json:"key"`
	Wav   string   `json:"wav"`
	Txt   string   `json:"txt"`
	NeLst []NESpan `json:"ne_lst"`
}

// UtteranceRecord matches one JSONL checkpoint line written by Python or Go runners.
type UtteranceRecord struct {
	Key                string   `json:"key"`
	Text               string   `json:"text"`
	AudioSec           float64  `json:"audio_sec"`
	ProcSec            float64  `json:"proc_sec"`
	DelayMs            *float64 `json:"delay_ms,omitempty"`
	AlgoDelayMs        *float64 `json:"algo_delay_ms,omitempty"`
	ComputeTailDelayMs *float64 `json:"compute_tail_delay_ms,omitempty"`
	FirstTokenDelayMs  *float64 `json:"first_token_delay_ms,omitempty"`
}

// TimingSummary matches timing.json written by all runners (Python + Go).
type TimingSummary struct {
	Model              string         `json:"model"`
	Mode               string         `json:"mode,omitempty"`
	ASRFile            string         `json:"asr_file"`
	ASRDir             string         `json:"asr_dir"`
	NumUtterances      int            `json:"num_utterances"`
	NumMissing         int            `json:"num_missing"`
	TotalAudioSec      float64        `json:"total_audio_sec"`
	ProcessingTimeSec  float64        `json:"processing_time_sec"`
	RTF                float64        `json:"rtf"`
	DelayMs            *float64       `json:"delay_ms"`
	P50DelayMs         *float64       `json:"p50_delay_ms"`
	P95DelayMs         *float64       `json:"p95_delay_ms"`
	AlgoDelayMs        *float64       `json:"algo_delay_ms"`
	ComputeTailDelayMs *float64       `json:"compute_tail_delay_ms"`
	FirstTokenDelayMs  *float64       `json:"first_token_delay_ms"`
	Extra              map[string]any `json:"extra,omitempty"`
}

// CommitEvent records one monotonic prefix commit emitted at a streaming chunk boundary.
type CommitEvent struct {
	ReceivedS   float64 `json:"received_s"`
	WallCommitS float64 `json:"wall_commit_s"`
	UnitStart   int     `json:"unit_start,omitempty"`
	UnitEnd     int     `json:"unit_end,omitempty"`
	CharStart   int     `json:"char_start"`
	CharEnd     int     `json:"char_end"`
	Text        string  `json:"text"`
	IsFinal     bool    `json:"is_final"`
}

// CommitTrace matches one JSONL row in commit_trace.jsonl emitted by delayed runners.
type CommitTrace struct {
	Key                 string        `json:"key"`
	Prediction          string        `json:"prediction"`
	DurationS           float64       `json:"duration_s"`
	ChunkMs             float64       `json:"chunk_ms"`
	HoldTokens          int           `json:"hold_tokens"`
	StableUpdates       int           `json:"stable_updates"`
	NChunks             int           `json:"n_chunks"`
	RevisedTokens       int           `json:"revised_tokens"`
	FinalFlushChars     int           `json:"final_flush_chars"`
	TotalCommittedChars int           `json:"total_committed_chars"`
	Commits             []CommitEvent `json:"commits"`
}

// CharTimestampEntry stores shared CTC forced-aligned end timestamps for one reference utterance.
type CharTimestampEntry struct {
	RefNorm   string    `json:"ref_norm"`
	DurationS float64   `json:"duration_s"`
	CharEndS  []float64 `json:"char_end_s"`
}

func LoadDatasetJSONL(path string) ([]DatasetItem, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var items []DatasetItem
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var item DatasetItem
		if err := json.Unmarshal(line, &item); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, lineNo, err)
		}
		items = append(items, item)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return items, nil
}

func LoadNEVocab(path string) ([]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 {
		return nil, nil
	}
	if raw[0] == '[' {
		var list []string
		if err := json.Unmarshal(raw, &list); err != nil {
			return nil, err
		}
		return list, nil
	}
	var m map[string]int
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("parse NE vocab %s: %w", path, err)
	}
	type kv struct {
		k string
		v int
	}
	pairs := make([]kv, 0, len(m))
	for k, v := range m {
		pairs = append(pairs, kv{k: k, v: v})
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].v != pairs[j].v {
			return pairs[i].v < pairs[j].v
		}
		return pairs[i].k < pairs[j].k
	})
	out := make([]string, len(pairs))
	for i, p := range pairs {
		out[i] = p.k
	}
	return out, nil
}

func WriteJSON(path string, v any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return err
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}

func ReadJSON(path string, dst any) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(raw, dst)
}

func SanitizeASRText(text string) string {
	clean := strings.ReplaceAll(text, "\r", " ")
	clean = strings.ReplaceAll(clean, "\n", " ")
	return strings.Join(strings.Fields(clean), " ")
}

type ASRPrediction struct {
	Key  string
	Text string
}

func WriteASRFile(path string, preds []ASRPrediction) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	for _, p := range preds {
		if _, err := fmt.Fprintf(w, "%s %s\n", p.Key, SanitizeASRText(p.Text)); err != nil {
			return err
		}
	}
	return w.Flush()
}

func LoadASRFile(path string) (map[string]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	preds := make(map[string]string)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r\n")
		if strings.TrimSpace(line) == "" {
			continue
		}
		// Split on first whitespace run (matching Python line.split(None, 1))
		idx := strings.IndexAny(line, " \t")
		if idx < 0 {
			preds[line] = ""
			continue
		}
		key := line[:idx]
		txt := strings.TrimLeft(line[idx+1:], " \t")
		preds[key] = txt
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return preds, nil
}

func ExpandHome(p string) string {
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[2:])
		}
	}
	return p
}

// ResolveWavPath mirrors scripts/change_wav_path.py (trailing 5 components under wavRoot).
func ResolveWavPath(rawWav, wavRoot string) string {
	norm := strings.ReplaceAll(rawWav, "\\", "/")
	if strings.TrimSpace(wavRoot) != "" {
		root, err := filepath.Abs(ExpandHome(wavRoot))
		if err != nil {
			root = ExpandHome(wavRoot)
		}
		rawParts := strings.Split(norm, "/")
		parts := make([]string, 0, len(rawParts))
		for _, p := range rawParts {
			if p != "" {
				parts = append(parts, p)
			}
		}
		var cands []string
		if len(parts) >= 5 {
			cands = append(cands, filepath.Join(append([]string{root}, parts[len(parts)-5:]...)...))
		}
		if len(parts) >= 4 {
			cands = append(cands, filepath.Join(append([]string{root}, parts[len(parts)-4:]...)...))
		}
		cands = append(cands, filepath.Join(root, filepath.FromSlash(norm)))
		for _, c := range cands {
			if st, err := os.Stat(c); err == nil && !st.IsDir() {
				return c
			}
		}
		return cands[0]
	}
	return ExpandHome(rawWav)
}

// GetWavDuration parses standard RIFF/WAVE headers in pure Go (handles extra metadata chunks).
func GetWavDuration(wavPath string) (float64, error) {
	f, err := os.Open(wavPath)
	if err != nil {
		return 0, err
	}
	defer f.Close()

	var header [12]byte
	if _, err := io.ReadFull(f, header[:]); err != nil {
		return 0, fmt.Errorf("read wav header %s: %w", wavPath, err)
	}
	if string(header[0:4]) != "RIFF" || string(header[8:12]) != "WAVE" {
		return 0, fmt.Errorf("not a RIFF/WAVE file: %s", wavPath)
	}

	var byteRate uint32
	var sampleRate uint32
	var numChannels uint16
	var bitsPerSample uint16
	var dataSize uint32
	foundFmt := false
	foundData := false

	var chunkHdr [8]byte
	for !(foundFmt && foundData) {
		if _, err := io.ReadFull(f, chunkHdr[:]); err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				break
			}
			return 0, err
		}
		chunkID := string(chunkHdr[0:4])
		chunkSize := binary.LittleEndian.Uint32(chunkHdr[4:8])

		switch chunkID {
		case "fmt ":
			if chunkSize < 16 {
				return 0, fmt.Errorf("invalid fmt chunk size %d in %s", chunkSize, wavPath)
			}
			fmtBuf := make([]byte, chunkSize)
			if _, err := io.ReadFull(f, fmtBuf); err != nil {
				return 0, err
			}
			numChannels = binary.LittleEndian.Uint16(fmtBuf[2:4])
			sampleRate = binary.LittleEndian.Uint32(fmtBuf[4:8])
			byteRate = binary.LittleEndian.Uint32(fmtBuf[8:12])
			bitsPerSample = binary.LittleEndian.Uint16(fmtBuf[14:16])
			foundFmt = true
		case "data":
			dataSize = chunkSize
			foundData = true
			if _, err := f.Seek(int64(chunkSize), io.SeekCurrent); err != nil {
				return 0, err
			}
		default:
			if _, err := f.Seek(int64(chunkSize), io.SeekCurrent); err != nil {
				return 0, err
			}
		}
		// RIFF chunks are word-aligned (pad byte if chunkSize is odd).
		if chunkSize%2 == 1 {
			if _, err := f.Seek(1, io.SeekCurrent); err != nil {
				return 0, err
			}
		}
	}

	if !foundFmt || !foundData {
		return 0, fmt.Errorf("incomplete WAV chunks in %s (fmt=%v data=%v)", wavPath, foundFmt, foundData)
	}
	if byteRate > 0 {
		return float64(dataSize) / float64(byteRate), nil
	}
	bytesPerSec := uint32(numChannels) * sampleRate * uint32(bitsPerSample/8)
	if bytesPerSec == 0 {
		return 0, fmt.Errorf("zero byte rate in %s", wavPath)
	}
	return float64(dataSize) / float64(bytesPerSec), nil
}

func LoadCheckpointJSONL(path string) (map[string]UtteranceRecord, error) {
	done := make(map[string]UtteranceRecord)
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return done, nil
		}
		return nil, err
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var rec UtteranceRecord
		if err := json.Unmarshal(line, &rec); err != nil {
			return nil, fmt.Errorf("corrupt checkpoint %s: %w", path, err)
		}
		if rec.Key != "" {
			done[rec.Key] = rec
		}
	}
	return done, sc.Err()
}

func AppendCheckpointJSONL(path string, rec UtteranceRecord) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	b, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	_, err = f.Write(b)
	return err
}

func LoadCommitTraceJSONL(path string) (map[string]CommitTrace, error) {
	out := make(map[string]CommitTrace)
	if strings.TrimSpace(path) == "" {
		return out, nil
	}
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return out, nil
		}
		return nil, err
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var tr CommitTrace
		if err := json.Unmarshal(line, &tr); err != nil {
			return nil, fmt.Errorf("parse commit trace %s: %w", path, err)
		}
		if tr.Key != "" {
			out[tr.Key] = tr
		}
	}
	return out, sc.Err()
}

func AppendCommitTraceJSONL(path string, tr CommitTrace) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	b, err := json.Marshal(tr)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	_, err = f.Write(b)
	return err
}

func LoadCharTimestamps(path string) (map[string]CharTimestampEntry, error) {
	out := make(map[string]CharTimestampEntry)
	if strings.TrimSpace(path) == "" {
		return out, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return out, nil
		}
		return nil, err
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("parse char timestamps %s: %w", path, err)
	}
	return out, nil
}

func RoundTo(v float64, decimals int) float64 {
	pow := math.Pow(10, float64(decimals))
	return math.Round(v*pow) / pow
}

func Percentile(vals []float64, p float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := make([]float64, len(vals))
	copy(cp, vals)
	sort.Float64s(cp)
	if len(cp) == 1 {
		return cp[0]
	}
	k := float64(len(cp)-1) * (p / 100.0)
	fl := int(math.Floor(k))
	cl := int(math.Ceil(k))
	if fl == cl {
		return cp[fl]
	}
	return cp[fl]*(float64(cl)-k) + cp[cl]*(k-float64(fl))
}

func MeanPtr(vals []float64, decimals int) *float64 {
	if len(vals) == 0 {
		return nil
	}
	sum := 0.0
	for _, v := range vals {
		sum += v
	}
	m := RoundTo(sum/float64(len(vals)), decimals)
	return &m
}

func PctPtr(vals []float64, p float64, decimals int) *float64 {
	if len(vals) == 0 {
		return nil
	}
	v := RoundTo(Percentile(vals, p), decimals)
	return &v
}

// SummarizeAndSaveRun writes ordered pred.asr + timing.json matching Python runners.
func SummarizeAndSaveRun(
	outDir string,
	modelLabel string,
	mode string,
	extra map[string]any,
	items []DatasetItem,
	records map[string]UtteranceRecord,
) (TimingSummary, error) {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return TimingSummary{}, err
	}

	preds := make([]ASRPrediction, 0, len(items))
	var totalAudio, totalProc float64
	var delays, algoDelays, tailDelays, ttftDelays []float64
	missing := 0

	for _, it := range items {
		rec, ok := records[it.Key]
		if !ok {
			missing++
			continue
		}
		preds = append(preds, ASRPrediction{Key: it.Key, Text: rec.Text})
		totalAudio += rec.AudioSec
		totalProc += rec.ProcSec
		if rec.DelayMs != nil {
			delays = append(delays, *rec.DelayMs)
		}
		if rec.AlgoDelayMs != nil {
			algoDelays = append(algoDelays, *rec.AlgoDelayMs)
		}
		if rec.ComputeTailDelayMs != nil {
			tailDelays = append(tailDelays, *rec.ComputeTailDelayMs)
		}
		if rec.FirstTokenDelayMs != nil {
			ttftDelays = append(ttftDelays, *rec.FirstTokenDelayMs)
		}
	}

	asrPath := filepath.Join(outDir, "pred.asr")
	if err := WriteASRFile(asrPath, preds); err != nil {
		return TimingSummary{}, err
	}

	rtf := 0.0
	if totalAudio > 0 {
		rtf = totalProc / totalAudio
	}
	summary := TimingSummary{
		Model:              modelLabel,
		Mode:               mode,
		ASRFile:            asrPath,
		ASRDir:             outDir,
		NumUtterances:      len(preds),
		NumMissing:         missing,
		TotalAudioSec:      RoundTo(totalAudio, 4),
		ProcessingTimeSec:  RoundTo(totalProc, 4),
		RTF:                RoundTo(rtf, 6),
		DelayMs:            MeanPtr(delays, 3),
		P50DelayMs:         PctPtr(delays, 50, 3),
		P95DelayMs:         PctPtr(delays, 95, 3),
		AlgoDelayMs:        MeanPtr(algoDelays, 3),
		ComputeTailDelayMs: MeanPtr(tailDelays, 3),
		FirstTokenDelayMs:  MeanPtr(ttftDelays, 3),
		Extra:              extra,
	}
	if err := WriteJSON(filepath.Join(outDir, "timing.json"), summary); err != nil {
		return TimingSummary{}, err
	}
	return summary, nil
}

// ChangeWavPathInPlace rewrites all `wav` paths in a JSONL dataset file using CopyNE's 5-part rule.
func ChangeWavPathInPlace(jsonlPath, fatherDir string) error {
	fatherAbs, err := filepath.Abs(ExpandHome(fatherDir))
	if err != nil {
		return err
	}
	raw, err := os.ReadFile(jsonlPath)
	if err != nil {
		return err
	}

	var out bytes.Buffer
	sc := bufio.NewScanner(bytes.NewReader(raw))
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var obj map[string]any
		if err := json.Unmarshal(line, &obj); err != nil {
			return err
		}
		if rawWav, ok := obj["wav"].(string); ok {
			parts := strings.Split(strings.ReplaceAll(rawWav, "\\", "/"), "/")
			if len(parts) > 5 {
				parts = parts[len(parts)-5:]
			}
			obj["wav"] = filepath.Join(append([]string{fatherAbs}, parts...)...)
		}
		enc := json.NewEncoder(&out)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(obj); err != nil {
			return err
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	return os.WriteFile(jsonlPath, out.Bytes(), 0o644)
}

// JSONToText converts dataset JSONL to CopyNE `<key> <txt>\n` format.
func JSONToText(jsonlPath, outPath string) error {
	items, err := LoadDatasetJSONL(jsonlPath)
	if err != nil {
		return err
	}
	preds := make([]ASRPrediction, len(items))
	for i, it := range items {
		preds[i] = ASRPrediction{Key: it.Key, Text: it.Txt}
	}
	return WriteASRFile(outPath, preds)
}

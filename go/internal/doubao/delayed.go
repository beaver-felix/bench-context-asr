package doubao

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"bench-context-asr/internal/iox"
)

type wavPCM struct {
	sampleRate    uint32
	numChannels   uint16
	bitsPerSample uint16
	blockAlign    uint16
	data          []byte
}

func readWAVPCM(wavPath string) (wavPCM, error) {
	f, err := os.Open(wavPath)
	if err != nil {
		return wavPCM{}, err
	}
	defer f.Close()

	var hdr [12]byte
	if _, err := io.ReadFull(f, hdr[:]); err != nil {
		return wavPCM{}, err
	}
	if string(hdr[0:4]) != "RIFF" || string(hdr[8:12]) != "WAVE" {
		return wavPCM{}, fmt.Errorf("not a RIFF/WAVE file: %s", wavPath)
	}

	var out wavPCM
	foundFmt, foundData := false, false
	var chunkHdr [8]byte
	for !(foundFmt && foundData) {
		if _, err := io.ReadFull(f, chunkHdr[:]); err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				break
			}
			return wavPCM{}, err
		}
		id := string(chunkHdr[0:4])
		sz := binary.LittleEndian.Uint32(chunkHdr[4:8])
		switch id {
		case "fmt ":
			buf := make([]byte, sz)
			if _, err := io.ReadFull(f, buf); err != nil {
				return wavPCM{}, err
			}
			if len(buf) < 16 {
				return wavPCM{}, fmt.Errorf("short fmt chunk in %s", wavPath)
			}
			out.numChannels = binary.LittleEndian.Uint16(buf[2:4])
			out.sampleRate = binary.LittleEndian.Uint32(buf[4:8])
			out.blockAlign = binary.LittleEndian.Uint16(buf[12:14])
			out.bitsPerSample = binary.LittleEndian.Uint16(buf[14:16])
			if out.blockAlign == 0 {
				out.blockAlign = out.numChannels * (out.bitsPerSample / 8)
			}
			foundFmt = true
		case "data":
			out.data = make([]byte, sz)
			if _, err := io.ReadFull(f, out.data); err != nil {
				return wavPCM{}, err
			}
			foundData = true
		default:
			if _, err := f.Seek(int64(sz), io.SeekCurrent); err != nil {
				return wavPCM{}, err
			}
		}
		if sz%2 == 1 {
			if _, err := f.Seek(1, io.SeekCurrent); err != nil {
				return wavPCM{}, err
			}
		}
	}
	if !foundFmt || !foundData || out.sampleRate == 0 || out.blockAlign == 0 {
		return wavPCM{}, fmt.Errorf("incomplete WAV PCM chunks in %s", wavPath)
	}
	return out, nil
}

// EncodeWAVPrefix constructs a valid RIFF/WAVE payload containing the first `numFrames` audio frames.
func EncodeWAVPrefix(pcm wavPCM, numFrames int) []byte {
	byteLen := numFrames * int(pcm.blockAlign)
	if byteLen > len(pcm.data) {
		byteLen = len(pcm.data)
	}
	byteRate := pcm.sampleRate * uint32(pcm.blockAlign)

	var body bytes.Buffer
	body.Grow(44 + byteLen)
	body.WriteString("WAVE")
	body.WriteString("fmt ")
	_ = binary.Write(&body, binary.LittleEndian, uint32(16))
	_ = binary.Write(&body, binary.LittleEndian, uint16(1)) // PCM
	_ = binary.Write(&body, binary.LittleEndian, pcm.numChannels)
	_ = binary.Write(&body, binary.LittleEndian, pcm.sampleRate)
	_ = binary.Write(&body, binary.LittleEndian, byteRate)
	_ = binary.Write(&body, binary.LittleEndian, pcm.blockAlign)
	_ = binary.Write(&body, binary.LittleEndian, pcm.bitsPerSample)
	body.WriteString("data")
	_ = binary.Write(&body, binary.LittleEndian, uint32(byteLen))
	body.Write(pcm.data[:byteLen])

	var out bytes.Buffer
	out.Grow(8 + body.Len())
	out.WriteString("RIFF")
	_ = binary.Write(&out, binary.LittleEndian, uint32(body.Len()))
	out.Write(body.Bytes())
	return out.Bytes()
}

// ChunkEndpointsFrames mirrors Python `chunk_endpoints_samples` for exact cross-model parity.
func ChunkEndpointsFrames(totalFrames int, sampleRate uint32, chunkMs float64) []int {
	if totalFrames <= 0 {
		return nil
	}
	step := int(math.Round(float64(sampleRate) * (chunkMs / 1000.0)))
	if step < 1 {
		step = 1
	}
	minFrames := int(math.Round(float64(sampleRate) * 0.4))
	if minFrames < 1 {
		minFrames = 1
	}
	var pts []int
	for pos := step; pos < totalFrames; pos += step {
		if pos >= minFrames && (len(pts) == 0 || pos > pts[len(pts)-1]) {
			pts = append(pts, pos)
		}
	}
	if len(pts) == 0 || pts[len(pts)-1] != totalFrames {
		pts = append(pts, totalFrames)
	}
	return pts
}

func reconcileMonotonicRunes(committed, current []rune) []rune {
	if len(committed) == 0 {
		return current
	}
	if len(current) >= len(committed) {
		same := true
		for i := range committed {
			if current[i] != committed[i] {
				same = false
				break
			}
		}
		if same {
			return current
		}
	}
	if len(current) <= len(committed) {
		cp := make([]rune, len(committed))
		copy(cp, committed)
		return cp
	}
	out := make([]rune, 0, len(current))
	out = append(out, committed...)
	out = append(out, current[len(committed):]...)
	return out
}

// StabilityHoldbackController is the exact Go counterpart of src/bench_asr/delay_policy.py.
type StabilityHoldbackController struct {
	AudioDurationS     float64
	HoldTokens         int
	StableUpdates      int
	ChunkMs            float64
	Committed          []rune
	Previous           []rune
	Ages               []int
	Commits            []iox.CommitEvent
	Revisions          int
	TotalComputeS      float64
	StreamClockS       float64
	FirstCommitWallS   *float64
	FinalFlushChars    int
	TotalCommittedChar int
	NChunks            int
}

func NewStabilityHoldbackController(audioDurS float64, holdTokens, stableUpdates int, chunkMs float64) *StabilityHoldbackController {
	if holdTokens < 0 {
		holdTokens = 0
	}
	if stableUpdates < 1 {
		stableUpdates = 1
	}
	return &StabilityHoldbackController{
		AudioDurationS: audioDurS,
		HoldTokens:     holdTokens,
		StableUpdates:  stableUpdates,
		ChunkMs:        chunkMs,
	}
}

func (c *StabilityHoldbackController) Update(rawText string, receivedS, computeS float64, isFinal bool) {
	cur := reconcileMonotonicRunes(c.Committed, []rune(strings.TrimSpace(rawText)))
	oldCut := len(c.Committed)

	c.TotalComputeS += computeS
	baseClock := c.StreamClockS
	if receivedS > baseClock {
		baseClock = receivedS
	}
	wallDoneS := baseClock + computeS
	c.StreamClockS = wallDoneS
	c.NChunks++

	newAges := make([]int, len(cur))
	equal := true
	for i, r := range cur {
		equal = equal && i < len(c.Previous) && r == c.Previous[i]
		if equal && i < len(c.Ages) {
			newAges[i] = c.Ages[i] + 1
		} else {
			newAges[i] = 1
		}
	}

	cut := len(cur)
	if !isFinal {
		stableCut := 0
		for _, age := range newAges {
			if age < c.StableUpdates {
				break
			}
			stableCut++
		}
		maxHold := len(cur) - c.HoldTokens
		if maxHold < 0 {
			maxHold = 0
		}
		cut = stableCut
		if maxHold < cut {
			cut = maxHold
		}
		if cut < oldCut {
			cut = oldCut
		}
	}

	common := 0
	minLen := len(cur)
	if len(c.Previous) < minLen {
		minLen = len(c.Previous)
	}
	for common < minLen && cur[common] == c.Previous[common] {
		common++
	}
	if len(c.Previous) > common {
		c.Revisions += len(c.Previous) - common
	}

	if cut > oldCut {
		delta := string(cur[oldCut:cut])
		charStart := c.TotalCommittedChar
		charEnd := charStart + len(cur[oldCut:cut])
		c.TotalCommittedChar = charEnd
		if isFinal {
			c.FinalFlushChars += len(cur[oldCut:cut])
		}
		if c.FirstCommitWallS == nil && strings.TrimSpace(delta) != "" {
			v := wallDoneS
			c.FirstCommitWallS = &v
		}
		c.Commits = append(c.Commits, iox.CommitEvent{
			ReceivedS:   iox.RoundTo(receivedS, 6),
			WallCommitS: iox.RoundTo(wallDoneS, 6),
			UnitStart:   oldCut,
			UnitEnd:     cut,
			CharStart:   charStart,
			CharEnd:     charEnd,
			Text:        delta,
			IsFinal:     isFinal,
		})
	}

	c.Committed = append([]rune(nil), cur[:cut]...)
	c.Previous = cur
	c.Ages = newAges
}

func recognizeBytesFlash(
	ctx context.Context,
	client *http.Client,
	wavBytes []byte,
	apiKey string,
	hotwords []string,
	boostingTableID string,
	enableITN bool,
	enablePunc bool,
	timeout time.Duration,
) (string, float64, error) {
	cfg := tiers["express"]
	audioField := map[string]any{
		"data":   base64.StdEncoding.EncodeToString(wavBytes),
		"format": "wav",
	}
	bodyBytes, err := BuildRequestBody(audioField, hotwords, boostingTableID, enableITN, enablePunc)
	if err != nil {
		return "", 0, err
	}

	t0 := time.Now()
	var lastErr error
	for attempt := 0; attempt < 4; attempt++ {
		reqCtx, cancel := context.WithTimeout(ctx, timeout)
		req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, cfg.flashURL, bytes.NewReader(bodyBytes))
		if err != nil {
			cancel()
			return "", 0, err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("x-api-key", apiKey)
		req.Header.Set("X-Api-Resource-Id", cfg.resourceID)
		req.Header.Set("X-Api-Request-Id", newUUIDv4())

		resp, err := client.Do(req)
		if err != nil {
			cancel()
			lastErr = fmt.Errorf("doubao delayed network error: %s", ScrubSecrets(err.Error()))
			if attempt < 3 {
				time.Sleep(time.Duration(1<<(attempt+1)) * time.Second)
				continue
			}
			return "", 0, lastErr
		}
		respBody, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		cancel()

		status := resp.Header.Get("X-Api-Status-Code")
		msg := resp.Header.Get("X-Api-Message")
		if status == "20000003" {
			return "", time.Since(t0).Seconds(), nil
		}
		if status == "20000000" {
			var parsed apiResponse
			if err := json.Unmarshal(respBody, &parsed); err != nil {
				return "", 0, fmt.Errorf("parse doubao json: %w", err)
			}
			return strings.TrimSpace(parsed.Result.Text), time.Since(t0).Seconds(), nil
		}
		lastErr = fmt.Errorf("doubao delayed error HTTP=%d code=%s msg=%s", resp.StatusCode, status, ScrubSecrets(msg))
		if (resp.StatusCode == 429 || resp.StatusCode >= 500) && attempt < 3 {
			time.Sleep(time.Duration(1<<(attempt+1)) * time.Second)
			continue
		}
		return "", 0, lastErr
	}
	return "", 0, lastErr
}

// RunDelayed runs Doubao Seed-ASR 2.0 in growing-prefix chunked delayed mode (Stability + Holdback).
func RunDelayed(ctx context.Context, cfg RunConfig, chunkMs float64, holdTokens, stableUpdates int) (iox.TimingSummary, error) {
	apiKey := strings.TrimSpace(os.Getenv("VOLCENGINE_API_KEY"))
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "[doubao_asr_delayed] SKIPPED: VOLCENGINE_API_KEY is not set.")
		return iox.TimingSummary{}, ErrMissingAPIKey
	}
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 4
	}
	if cfg.TimeoutSec <= 0 {
		cfg.TimeoutSec = 120
	}
	if cfg.MaxHotwordChars <= 0 {
		cfg.MaxHotwordChars = 4800
	}
	if chunkMs <= 0 {
		chunkMs = 2000.0
	}

	boostingID := cfg.BoostingTableID
	if boostingID == "" {
		boostingID = strings.TrimSpace(os.Getenv("VOLCENGINE_BOOSTING_TABLE_ID"))
	}

	var hotwords []string
	if cfg.Mode == "w_hotword" && cfg.NEVocabPath != "" {
		allHW, err := iox.LoadNEVocab(cfg.NEVocabPath)
		if err != nil {
			return iox.TimingSummary{}, err
		}
		charTotal := 0
		for _, w := range allHW {
			l := len([]rune(w))
			if charTotal+l > cfg.MaxHotwordChars {
				break
			}
			hotwords = append(hotwords, w)
			charTotal += l
		}
	}

	items, err := iox.LoadDatasetJSONL(cfg.DatasetPath)
	if err != nil {
		return iox.TimingSummary{}, err
	}
	if cfg.MaxSamples > 0 && cfg.MaxSamples < len(items) {
		items = items[:cfg.MaxSamples]
	}

	if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
		return iox.TimingSummary{}, err
	}
	ckptPath := filepath.Join(cfg.OutDir, "utterance_timings.jsonl")
	tracePath := filepath.Join(cfg.OutDir, "commit_trace.jsonl")
	if cfg.NoResume {
		_ = os.Remove(ckptPath)
		_ = os.Remove(tracePath)
	}
	doneRecords, err := iox.LoadCheckpointJSONL(ckptPath)
	if err != nil {
		return iox.TimingSummary{}, err
	}
	var pending []iox.DatasetItem
	for _, it := range items {
		if _, ok := doneRecords[it.Key]; !ok {
			pending = append(pending, it)
		}
	}

	client := &http.Client{
		Transport: &http.Transport{
			MaxIdleConns:        cfg.Concurrency * 2,
			MaxIdleConnsPerHost: cfg.Concurrency * 2,
			IdleConnTimeout:     90 * time.Second,
		},
	}

	var mu sync.Mutex
	var completed int64
	var firstErr error
	var errOnce sync.Once
	jobs := make(chan iox.DatasetItem, len(pending))
	for _, it := range pending {
		jobs <- it
	}
	close(jobs)

	var wg sync.WaitGroup
	for w := 0; w < cfg.Concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for it := range jobs {
				if ctx.Err() != nil {
					return
				}
				wp := iox.ResolveWavPath(it.Wav, cfg.WavRoot)
				pcm, err := readWAVPCM(wp)
				if err != nil {
					errOnce.Do(func() { firstErr = fmt.Errorf("wav %s: %w", wp, err) })
					return
				}
				totalFrames := len(pcm.data) / int(pcm.blockAlign)
				dur := float64(totalFrames) / float64(pcm.sampleRate)
				endpoints := ChunkEndpointsFrames(totalFrames, pcm.sampleRate, chunkMs)
				ctrl := NewStabilityHoldbackController(dur, holdTokens, stableUpdates, chunkMs)

				for _, endFrame := range endpoints {
					isFinal := endFrame == totalFrames
					receivedS := float64(endFrame) / float64(pcm.sampleRate)
					prefixWav := EncodeWAVPrefix(pcm, endFrame)
					txt, apiSec, err := recognizeBytesFlash(
						ctx, client, prefixWav, apiKey, hotwords, boostingID,
						cfg.EnableITN, cfg.EnablePunc, time.Duration(cfg.TimeoutSec)*time.Second,
					)
					if err != nil {
						errOnce.Do(func() { firstErr = fmt.Errorf("utt %s chunk %d: %w", it.Key, endFrame, err) })
						return
					}
					ctrl.Update(txt, receivedS, apiSec, isFinal)
				}

				finalText := string(ctrl.Committed)
				tailMs := math.Max(0.0, (ctrl.StreamClockS-dur)*1000.0)
				algoMs := chunkMs
				totalMs := iox.RoundTo(algoMs+tailMs, 3)
				tailRounded := iox.RoundTo(tailMs, 3)
				ttftMs := totalMs
				if ctrl.FirstCommitWallS != nil {
					ttftMs = iox.RoundTo(*ctrl.FirstCommitWallS*1000.0, 3)
				}

				rec := iox.UtteranceRecord{
					Key:                it.Key,
					Text:               finalText,
					AudioSec:           iox.RoundTo(dur, 6),
					ProcSec:            iox.RoundTo(ctrl.TotalComputeS, 6),
					DelayMs:            &totalMs,
					AlgoDelayMs:        &algoMs,
					ComputeTailDelayMs: &tailRounded,
					FirstTokenDelayMs:  &ttftMs,
				}
				tr := iox.CommitTrace{
					Key:                 it.Key,
					Prediction:          finalText,
					DurationS:           iox.RoundTo(dur, 6),
					ChunkMs:             chunkMs,
					HoldTokens:          holdTokens,
					StableUpdates:       stableUpdates,
					NChunks:             ctrl.NChunks,
					RevisedTokens:       ctrl.Revisions,
					FinalFlushChars:     ctrl.FinalFlushChars,
					TotalCommittedChars: ctrl.TotalCommittedChar,
					Commits:             ctrl.Commits,
				}

				mu.Lock()
				if err := iox.AppendCheckpointJSONL(ckptPath, rec); err != nil {
					errOnce.Do(func() { firstErr = err })
				} else if err := iox.AppendCommitTraceJSONL(tracePath, tr); err != nil {
					errOnce.Do(func() { firstErr = err })
				} else {
					doneRecords[it.Key] = rec
				}
				mu.Unlock()

				n := atomic.AddInt64(&completed, 1)
				if n%25 == 0 || int(n) == len(pending) {
					fmt.Printf("[doubao_asr_delayed] (%s) progress: %d/%d\n", cfg.Mode, n, len(pending))
				}
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return iox.TimingSummary{}, firstErr
	}

	label := fmt.Sprintf("Doubao-ASR (%s, S%d+H%d @ %dms)", map[bool]string{true: "w/ hotword", false: "w/o hotword"}[cfg.Mode == "w_hotword"], stableUpdates, holdTokens, int(chunkMs))
	extra := map[string]any{
		"delay_policy":   "stability_holdback",
		"chunk_ms":       chunkMs,
		"hold_tokens":    holdTokens,
		"stable_updates": stableUpdates,
		"n_hotwords":     len(hotwords),
		"runtime":        "go",
	}
	return iox.SummarizeAndSaveRun(cfg.OutDir, label, cfg.Mode, extra, items, doneRecords)
}

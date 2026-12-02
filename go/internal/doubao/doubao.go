package doubao

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"bench-context-asr/internal/iox"
)

const apiBase = "https://openspeech.bytedance.com/api/v3/auc/bigmodel"

// ErrMissingAPIKey signals that VOLCENGINE_API_KEY is unset so the orchestrator can skip cleanly.
var ErrMissingAPIKey = errors.New("VOLCENGINE_API_KEY is not set")

type tierCfg struct {
	resourceID string
	submitURL  string
	queryURL   string
	flashURL   string
	isFlash    bool
}

var tiers = map[string]tierCfg{
	"express": {
		resourceID: "volc.bigasr.auc_turbo",
		flashURL:   apiBase + "/recognize/flash",
		isFlash:    true,
	},
	"standard": {
		resourceID: "volc.seedasr.auc",
		submitURL:  apiBase + "/submit",
		queryURL:   apiBase + "/query",
		isFlash:    false,
	},
}

var secretParamRe = regexp.MustCompile(`(?i)(X-Tos-[A-Za-z-]+|Signature|Expires)(=|"\s*:\s*"|'\s*:\s*')([^&\s"')<>]*)`)

// ScrubSecrets redacts both literal process credentials and signed URL/JSON parameters.
func ScrubSecrets(text string) string {
	out := text
	for _, k := range []string{"VOLCENGINE_API_KEY", "VOLCENGINE_SECRET_ACCESS_KEY", "VOLCENGINE_ACCESS_KEY_ID"} {
		if val := strings.TrimSpace(os.Getenv(k)); len(val) >= 8 {
			out = strings.ReplaceAll(out, val, "***")
		}
	}
	return secretParamRe.ReplaceAllString(out, "${1}${2}***")
}

func newUUIDv4() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		// Deterministic fallback only if OS entropy unexpectedly fails.
		now := time.Now().UnixNano()
		for i := range b {
			b[i] = byte(now >> uint((i%8)*8))
		}
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

func hmacSHA256(key []byte, msg string) []byte {
	mac := hmac.New(sha256.New, key)
	mac.Write([]byte(msg))
	return mac.Sum(nil)
}

func rfc3986Encode(s string, keepSlash bool) string {
	var sb strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
			c == '-' || c == '_' || c == '.' || c == '~' || (keepSlash && c == '/') {
			sb.WriteByte(c)
		} else {
			fmt.Fprintf(&sb, "%%%02X", c)
		}
	}
	return sb.String()
}

// SignTOSV4 generates a Volcengine TOS V4 presigned URL (matching vahnxu/doubao-asr).
func SignTOSV4(method, rawURL, ak, sk, region string, expiresSec int, now time.Time) (string, error) {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return "", err
	}
	utc := now.UTC()
	dateStamp := utc.Format("20060102")
	amzDate := utc.Format("20060102T150405Z")
	credScope := fmt.Sprintf("%s/%s/tos/request", dateStamp, region)
	signedHeaders := "host"
	canonicalHeaders := fmt.Sprintf("host:%s\n", parsed.Hostname())

	params := map[string]string{
		"X-Tos-Algorithm":     "TOS4-HMAC-SHA256",
		"X-Tos-Credential":    fmt.Sprintf("%s/%s", ak, credScope),
		"X-Tos-Date":          amzDate,
		"X-Tos-Expires":       fmt.Sprintf("%d", expiresSec),
		"X-Tos-SignedHeaders": signedHeaders,
	}
	keys := make([]string, 0, len(params))
	for k := range params {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	qsParts := make([]string, len(keys))
	for i, k := range keys {
		qsParts[i] = rfc3986Encode(k, false) + "=" + rfc3986Encode(params[k], false)
	}
	canonicalQS := strings.Join(qsParts, "&")

	canonicalReq := strings.Join([]string{
		method,
		rfc3986Encode(parsed.Path, true),
		canonicalQS,
		canonicalHeaders,
		signedHeaders,
		"UNSIGNED-PAYLOAD",
	}, "\n")

	reqHash := sha256.Sum256([]byte(canonicalReq))
	stringToSign := strings.Join([]string{
		"TOS4-HMAC-SHA256",
		amzDate,
		credScope,
		hex.EncodeToString(reqHash[:]),
	}, "\n")

	kDate := hmacSHA256([]byte(sk), dateStamp)
	kRegion := hmacSHA256(kDate, region)
	kService := hmacSHA256(kRegion, "tos")
	kSigning := hmacSHA256(kService, "request")
	sig := hex.EncodeToString(hmacSHA256(kSigning, stringToSign))

	return fmt.Sprintf("%s://%s%s?%s&X-Tos-Signature=%s", parsed.Scheme, parsed.Hostname(), parsed.Path, canonicalQS, sig), nil
}

type tosConfig struct {
	ak     string
	sk     string
	bucket string
	region string
}

func uploadToTOS(ctx context.Context, client *http.Client, wavPath string, cfg tosConfig) (string, error) {
	objectKey := fmt.Sprintf("bench-context-asr/%s.wav", newUUIDv4())
	urlRaw := fmt.Sprintf("https://%s.tos-%s.volces.com/%s", cfg.bucket, cfg.region, objectKey)
	putURL, err := SignTOSV4(http.MethodPut, urlRaw, cfg.ak, cfg.sk, cfg.region, 300, time.Now())
	if err != nil {
		return "", err
	}
	data, err := os.ReadFile(wavPath)
	if err != nil {
		return "", err
	}

	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPut, putURL, bytes.NewReader(data))
		if err != nil {
			return "", err
		}
		req.Header.Set("Content-Type", "audio/wav")
		resp, err := client.Do(req)
		if err == nil {
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusCreated {
				return SignTOSV4(http.MethodGet, urlRaw, cfg.ak, cfg.sk, cfg.region, 3600, time.Now())
			}
			lastErr = fmt.Errorf("TOS PUT status=%d: %s", resp.StatusCode, ScrubSecrets(string(body)))
		} else {
			lastErr = fmt.Errorf("TOS PUT error: %s", ScrubSecrets(err.Error()))
		}
		if attempt < 2 {
			time.Sleep(time.Duration(1<<(attempt+1)) * time.Second)
		}
	}
	return "", lastErr
}

// BuildRequestBody constructs the Volcengine Seed-ASR 2.0 request payload.
func BuildRequestBody(
	audioField map[string]any,
	hotwords []string,
	boostingTableID string,
	enableITN bool,
	enablePunc bool,
) ([]byte, error) {
	reqMap := map[string]any{
		"model_name":          "bigmodel",
		"enable_itn":          enableITN,
		"enable_punc":         enablePunc,
		"enable_ddc":          false,
		"show_utterances":     false,
		"enable_speaker_info": false,
	}
	corpus := map[string]any{}
	if boostingTableID != "" {
		corpus["boosting_table_id"] = boostingTableID
	}
	if len(hotwords) > 0 {
		type hw struct {
			Word string `json:"word"`
		}
		hwList := make([]hw, len(hotwords))
		for i, w := range hotwords {
			hwList[i] = hw{Word: w}
		}
		ctxBytes, err := json.Marshal(map[string]any{"hotwords": hwList})
		if err != nil {
			return nil, err
		}
		corpus["context"] = string(ctxBytes)
	}
	if len(corpus) > 0 {
		reqMap["corpus"] = corpus
	}

	payload := map[string]any{
		"user":    map[string]string{"uid": "bench-context-asr"},
		"audio":   audioField,
		"request": reqMap,
	}
	return json.Marshal(payload)
}

type apiResponse struct {
	Result struct {
		Text string `json:"text"`
	} `json:"result"`
}

func recognizeOne(
	ctx context.Context,
	client *http.Client,
	wavPath string,
	apiKey string,
	tier string,
	hotwords []string,
	boostingTableID string,
	tos *tosConfig,
	enableITN bool,
	enablePunc bool,
	timeout time.Duration,
) (string, float64, error) {
	cfg, ok := tiers[tier]
	if !ok {
		return "", 0, fmt.Errorf("unknown doubao tier: %s", tier)
	}

	var audioField map[string]any
	if tos != nil {
		u, err := uploadToTOS(ctx, client, wavPath, *tos)
		if err != nil {
			return "", 0, err
		}
		audioField = map[string]any{"url": u, "format": "wav"}
	} else if cfg.isFlash {
		raw, err := os.ReadFile(wavPath)
		if err != nil {
			return "", 0, err
		}
		audioField = map[string]any{
			"data":   base64.StdEncoding.EncodeToString(raw),
			"format": "wav",
		}
	} else {
		return "", 0, errors.New("doubao standard tier requires TOS env vars (VOLCENGINE_ACCESS_KEY_ID, VOLCENGINE_SECRET_ACCESS_KEY, VOLCENGINE_TOS_BUCKET) or use --tier express")
	}

	bodyBytes, err := BuildRequestBody(audioField, hotwords, boostingTableID, enableITN, enablePunc)
	if err != nil {
		return "", 0, err
	}

	t0 := time.Now()
	if cfg.isFlash {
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
				lastErr = fmt.Errorf("doubao express network error: %s", ScrubSecrets(err.Error()))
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
			lastErr = fmt.Errorf("doubao express error HTTP=%d code=%s msg=%s", resp.StatusCode, status, ScrubSecrets(msg))
			if (resp.StatusCode == 429 || resp.StatusCode >= 500) && attempt < 3 {
				time.Sleep(time.Duration(1<<(attempt+1)) * time.Second)
				continue
			}
			return "", 0, lastErr
		}
		return "", 0, lastErr
	}

	// Standard async submit -> poll flow
	reqID := newUUIDv4()
	reqCtx, cancel := context.WithTimeout(ctx, 60*time.Second)
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, cfg.submitURL, bytes.NewReader(bodyBytes))
	if err != nil {
		cancel()
		return "", 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", apiKey)
	req.Header.Set("X-Api-Resource-Id", cfg.resourceID)
	req.Header.Set("X-Api-Request-Id", reqID)
	req.Header.Set("X-Api-Sequence", "-1")

	resp, err := client.Do(req)
	cancel()
	if err != nil {
		return "", 0, fmt.Errorf("doubao submit failed: %s", ScrubSecrets(err.Error()))
	}
	resp.Body.Close()
	if sc := resp.Header.Get("X-Api-Status-Code"); sc != "20000000" {
		return "", 0, fmt.Errorf("doubao submit error code=%s msg=%s", sc, ScrubSecrets(resp.Header.Get("X-Api-Message")))
	}

	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		qCtx, qCancel := context.WithTimeout(ctx, 30*time.Second)
		qReq, err := http.NewRequestWithContext(qCtx, http.MethodPost, cfg.queryURL, bytes.NewReader([]byte("{}")))
		if err != nil {
			qCancel()
			return "", 0, err
		}
		qReq.Header.Set("Content-Type", "application/json")
		qReq.Header.Set("x-api-key", apiKey)
		qReq.Header.Set("X-Api-Resource-Id", cfg.resourceID)
		qReq.Header.Set("X-Api-Request-Id", reqID)
		qResp, err := client.Do(qReq)
		if err != nil {
			qCancel()
			return "", 0, fmt.Errorf("doubao query network error: %s", ScrubSecrets(err.Error()))
		}
		qBody, _ := io.ReadAll(qResp.Body)
		qResp.Body.Close()
		qCancel()

		qs := qResp.Header.Get("X-Api-Status-Code")
		switch qs {
		case "20000000":
			var parsed apiResponse
			if err := json.Unmarshal(qBody, &parsed); err != nil {
				return "", 0, err
			}
			return strings.TrimSpace(parsed.Result.Text), time.Since(t0).Seconds(), nil
		case "20000003":
			return "", time.Since(t0).Seconds(), nil
		case "20000001", "20000002":
			time.Sleep(1 * time.Second)
		default:
			return "", 0, fmt.Errorf("doubao query error code=%s msg=%s", qs, ScrubSecrets(qResp.Header.Get("X-Api-Message")))
		}
	}
	return "", 0, fmt.Errorf("doubao standard poll timed out after %s for %s", timeout, filepath.Base(wavPath))
}

type RunConfig struct {
	Mode            string // "wo_hotword" | "w_hotword"
	DatasetPath     string
	NEVocabPath     string
	WavRoot         string
	OutDir          string
	Tier            string // "express" | "standard"
	BoostingTableID string
	MaxHotwordChars int
	EnableITN       bool
	EnablePunc      bool
	Concurrency     int
	TimeoutSec      int
	MaxSamples      int // <=0 means all
	NoResume        bool
}

func Run(ctx context.Context, cfg RunConfig) (iox.TimingSummary, error) {
	apiKey := strings.TrimSpace(os.Getenv("VOLCENGINE_API_KEY"))
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "[doubao_asr] SKIPPED: VOLCENGINE_API_KEY is not set.")
		fmt.Fprintln(os.Stderr, "To enable Doubao-ASR (Seed-ASR 2.0):")
		fmt.Fprintln(os.Stderr, "  1. Get UUID API key from https://console.volcengine.com/speech/new/")
		fmt.Fprintln(os.Stderr, "  2. export VOLCENGINE_API_KEY='<uuid>'")
		fmt.Fprintln(os.Stderr, "  3. (Optional for express tier, required for standard tier) Set TOS env vars:")
		fmt.Fprintln(os.Stderr, "     VOLCENGINE_ACCESS_KEY_ID, VOLCENGINE_SECRET_ACCESS_KEY, VOLCENGINE_TOS_BUCKET, VOLCENGINE_TOS_REGION")
		return iox.TimingSummary{}, ErrMissingAPIKey
	}

	if cfg.Tier == "" {
		cfg.Tier = "express"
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

	var tos *tosConfig
	ak := strings.TrimSpace(os.Getenv("VOLCENGINE_ACCESS_KEY_ID"))
	sk := strings.TrimSpace(os.Getenv("VOLCENGINE_SECRET_ACCESS_KEY"))
	bucket := strings.TrimSpace(os.Getenv("VOLCENGINE_TOS_BUCKET"))
	region := strings.TrimSpace(os.Getenv("VOLCENGINE_TOS_REGION"))
	if region == "" {
		region = "cn-hongkong"
	}
	if ak != "" && sk != "" && bucket != "" {
		tos = &tosConfig{ak: ak, sk: sk, bucket: bucket, region: region}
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
		fmt.Printf("[doubao_asr] Loaded %d/%d hotwords (%d chars) for corpus.context\n", len(hotwords), len(allHW), charTotal)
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
	if cfg.NoResume {
		_ = os.Remove(ckptPath)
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
				dur, err := iox.GetWavDuration(wp)
				if err != nil {
					errOnce.Do(func() { firstErr = fmt.Errorf("wav %s: %w", wp, err) })
					return
				}
				text, apiSec, err := recognizeOne(
					ctx, client, wp, apiKey, cfg.Tier, hotwords, boostingID,
					tos, cfg.EnableITN, cfg.EnablePunc, time.Duration(cfg.TimeoutSec)*time.Second,
				)
				if err != nil {
					errOnce.Do(func() { firstErr = fmt.Errorf("utt %s: %w", it.Key, err) })
					return
				}
				delayMs := iox.RoundTo(apiSec*1000.0, 3)
				zero := 0.0
				rec := iox.UtteranceRecord{
					Key:                it.Key,
					Text:               text,
					AudioSec:           iox.RoundTo(dur, 6),
					ProcSec:            iox.RoundTo(apiSec, 6),
					DelayMs:            &delayMs,
					AlgoDelayMs:        &zero,
					ComputeTailDelayMs: &delayMs,
					FirstTokenDelayMs:  &delayMs,
				}
				mu.Lock()
				if err := iox.AppendCheckpointJSONL(ckptPath, rec); err != nil {
					errOnce.Do(func() { firstErr = err })
				} else {
					doneRecords[it.Key] = rec
				}
				mu.Unlock()

				n := atomic.AddInt64(&completed, 1)
				if n%25 == 0 || int(n) == len(pending) {
					fmt.Printf("[doubao_asr] (%s) progress: %d/%d\n", cfg.Mode, n, len(pending))
				}
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return iox.TimingSummary{}, firstErr
	}

	label := "Doubao-ASR (w/o hotword)"
	if cfg.Mode == "w_hotword" {
		label = "Doubao-ASR (w/ hotword)"
	}
	transport := "base64"
	if tos != nil {
		transport = "tos"
	}
	extra := map[string]any{
		"tier":              cfg.Tier,
		"transport":         transport,
		"n_hotwords":        len(hotwords),
		"boosting_table_id": boostingID,
		"enable_itn":        cfg.EnableITN,
		"enable_punc":       cfg.EnablePunc,
		"concurrency":       cfg.Concurrency,
		"runtime":           "go",
	}
	timing, err := iox.SummarizeAndSaveRun(cfg.OutDir, label, cfg.Mode, extra, items, doneRecords)
	if err != nil {
		return iox.TimingSummary{}, err
	}
	delayVal := 0.0
	if timing.DelayMs != nil {
		delayVal = *timing.DelayMs
	}
	fmt.Printf("[doubao_asr] Finished (%s): utts=%d, proc=%.2fs, audio=%.2fs, RTF=%.4f, delay=%.1fms\n",
		cfg.Mode, timing.NumUtterances, timing.ProcessingTimeSec, timing.TotalAudioSec, timing.RTF, delayVal)
	return timing, nil
}

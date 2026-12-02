package doubao_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/url"
	"strings"
	"testing"
	"time"

	"bench-context-asr/internal/doubao"
)

func TestSignTOSV4(t *testing.T) {
	fixed := time.Date(2026, 3, 15, 10, 20, 30, 0, time.UTC)
	signed, err := doubao.SignTOSV4(
		"PUT",
		"https://my-bucket.tos-cn-hongkong.volces.com/bench-context-asr/test.wav",
		"AKTEST123456",
		"SKSECRET987654",
		"cn-hongkong",
		300,
		fixed,
	)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := url.Parse(signed)
	if err != nil {
		t.Fatal(err)
	}
	q := parsed.Query()
	if q.Get("X-Tos-Algorithm") != "TOS4-HMAC-SHA256" {
		t.Fatalf("unexpected algorithm: %q", q.Get("X-Tos-Algorithm"))
	}
	if q.Get("X-Tos-Date") != "20260315T102030Z" {
		t.Fatalf("unexpected date: %q", q.Get("X-Tos-Date"))
	}
	if q.Get("X-Tos-Credential") != "AKTEST123456/20260315/cn-hongkong/tos/request" {
		t.Fatalf("unexpected credential: %q", q.Get("X-Tos-Credential"))
	}
	if q.Get("X-Tos-Expires") != "300" || q.Get("X-Tos-SignedHeaders") != "host" {
		t.Fatalf("unexpected expires/headers: %v", q)
	}
	sig := q.Get("X-Tos-Signature")
	if len(sig) != 64 {
		t.Fatalf("expected 64-hex-char SHA256 signature, got %q (len=%d)", sig, len(sig))
	}

	// Deterministic check
	signed2, err := doubao.SignTOSV4(
		"PUT",
		"https://my-bucket.tos-cn-hongkong.volces.com/bench-context-asr/test.wav",
		"AKTEST123456",
		"SKSECRET987654",
		"cn-hongkong",
		300,
		fixed,
	)
	if err != nil {
		t.Fatal(err)
	}
	if signed != signed2 {
		t.Fatalf("SignTOSV4 not deterministic:\n%s\nvs\n%s", signed, signed2)
	}
}

func TestScrubSecrets(t *testing.T) {
	t.Setenv("VOLCENGINE_API_KEY", "12345678-secret-api-key")
	t.Setenv("VOLCENGINE_SECRET_ACCESS_KEY", "super-secret-tos-key")

	raw := "err url=https://b.tos.volces.com/a.wav?X-Tos-Signature=deadbeef&Expires=300 key=12345678-secret-api-key sk=super-secret-tos-key"
	scrubbed := doubao.ScrubSecrets(raw)

	for _, forbidden := range []string{"12345678-secret-api-key", "super-secret-tos-key", "deadbeef"} {
		if strings.Contains(scrubbed, forbidden) {
			t.Fatalf("secret %q leaked in scrubbed text: %s", forbidden, scrubbed)
		}
	}
	if !strings.Contains(scrubbed, "X-Tos-Signature=***") {
		t.Fatalf("expected X-Tos-Signature redacted, got: %s", scrubbed)
	}
}

func TestBuildRequestBodyHotwords(t *testing.T) {
	audio := map[string]any{"data": "AAAA", "format": "wav"}

	// Without hotwords or boosting table -> corpus omitted
	rawNoHW, err := doubao.BuildRequestBody(audio, nil, "", false, false)
	if err != nil {
		t.Fatal(err)
	}
	var obj1 map[string]any
	if err := json.Unmarshal(rawNoHW, &obj1); err != nil {
		t.Fatal(err)
	}
	req1 := obj1["request"].(map[string]any)
	if _, hasCorpus := req1["corpus"]; hasCorpus {
		t.Fatalf("expected no corpus when hotwords and boosting_table_id empty, got %v", req1)
	}

	// With hotwords + boosting_table_id
	rawHW, err := doubao.BuildRequestBody(audio, []string{"北京", "阿里巴巴"}, "bt-999", false, false)
	if err != nil {
		t.Fatal(err)
	}
	var obj2 map[string]any
	if err := json.Unmarshal(rawHW, &obj2); err != nil {
		t.Fatal(err)
	}
	req2 := obj2["request"].(map[string]any)
	corpus := req2["corpus"].(map[string]any)
	if corpus["boosting_table_id"] != "bt-999" {
		t.Fatalf("unexpected boosting_table_id: %v", corpus["boosting_table_id"])
	}
	ctxStr, ok := corpus["context"].(string)
	if !ok {
		t.Fatalf("expected corpus.context JSON string, got %T", corpus["context"])
	}
	var hwPayload struct {
		Hotwords []struct {
			Word string `json:"word"`
		} `json:"hotwords"`
	}
	if err := json.Unmarshal([]byte(ctxStr), &hwPayload); err != nil {
		t.Fatal(err)
	}
	if len(hwPayload.Hotwords) != 2 || hwPayload.Hotwords[0].Word != "北京" || hwPayload.Hotwords[1].Word != "阿里巴巴" {
		t.Fatalf("unexpected hotwords payload: %+v", hwPayload)
	}
}

func TestRunSkipsWithoutAPIKey(t *testing.T) {
	t.Setenv("VOLCENGINE_API_KEY", "")
	_, err := doubao.Run(context.Background(), doubao.RunConfig{
		Mode:   "wo_hotword",
		OutDir: t.TempDir(),
	})
	if !errors.Is(err, doubao.ErrMissingAPIKey) {
		t.Fatalf("expected ErrMissingAPIKey, got %v", err)
	}
	_, err = doubao.RunDelayed(context.Background(), doubao.RunConfig{
		Mode:   "w_hotword",
		OutDir: t.TempDir(),
	}, 2000.0, 3, 2)
	if !errors.Is(err, doubao.ErrMissingAPIKey) {
		t.Fatalf("expected ErrMissingAPIKey in RunDelayed, got %v", err)
	}
}

func TestStabilityHoldbackControllerAndEndpoints(t *testing.T) {
	// 4.5s @ 16kHz = 72000 frames -> endpoints at 32000 (2.0s), 64000 (4.0s), 72000 (4.5s)
	pts := doubao.ChunkEndpointsFrames(72000, 16000, 2000.0)
	if len(pts) != 3 || pts[0] != 32000 || pts[1] != 64000 || pts[2] != 72000 {
		t.Fatalf("unexpected chunk endpoints: %v", pts)
	}

	ctrl := doubao.NewStabilityHoldbackController(4.5, 3, 2, 2000.0)
	// Chunk 1 (t=2.0s, compute=0.2s): 6 chars, age=1 (<2) -> commit 0
	ctrl.Update("我爱北京天安", 2.0, 0.2, false)
	if len(ctrl.Committed) != 0 {
		t.Fatalf("expected 0 committed after chunk 1 (S=2), got %q", string(ctrl.Committed))
	}
	// Chunk 2 (t=4.0s, compute=0.3s): 7 chars matching first 6 -> stable=6, holdback 7-3=4 -> commit 4 ("我爱北京")
	ctrl.Update("我爱北京天安门", 4.0, 0.3, false)
	if string(ctrl.Committed) != "我爱北京" {
		t.Fatalf("expected committed '我爱北京' after chunk 2 (S=2, H=3), got %q", string(ctrl.Committed))
	}
	// Chunk 3 (t=4.5s final, compute=0.25s): flush remaining 3 chars ("天安门")
	ctrl.Update("我爱北京天安门", 4.5, 0.25, true)
	if string(ctrl.Committed) != "我爱北京天安门" {
		t.Fatalf("expected full final commit, got %q", string(ctrl.Committed))
	}
	if len(ctrl.Commits) != 2 || ctrl.FinalFlushChars != 3 || ctrl.TotalCommittedChar != 7 {
		t.Fatalf("unexpected commit trace summary: commits=%+v flush=%d total=%d", ctrl.Commits, ctrl.FinalFlushChars, ctrl.TotalCommittedChar)
	}
	if ctrl.Commits[0].ReceivedS != 4.0 || ctrl.Commits[0].WallCommitS != 4.3 {
		t.Fatalf("unexpected chunk 2 commit times: %+v", ctrl.Commits[0])
	}
	if ctrl.Commits[1].ReceivedS != 4.5 || ctrl.Commits[1].WallCommitS != 4.75 {
		t.Fatalf("unexpected final commit times: %+v", ctrl.Commits[1])
	}
}

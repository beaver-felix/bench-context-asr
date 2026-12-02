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
}

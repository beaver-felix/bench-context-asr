package metrics_test

import (
	"bytes"
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"bench-context-asr/internal/aggregate"
	"bench-context-asr/internal/iox"
	"bench-context-asr/internal/metrics"
	"bench-context-asr/internal/textnorm"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	// go/internal/metrics -> repo root is ../../..
	root := filepath.Clean(filepath.Join(wd, "..", "..", ".."))
	if _, err := os.Stat(filepath.Join(root, "data_to_upload")); err != nil {
		t.Fatalf("could not locate repo root from %s: %v", wd, err)
	}
	return root
}

func uvPythonCmd(t *testing.T, root string, args ...string) *exec.Cmd {
	t.Helper()
	envDir := filepath.Join(root, "envs", "zipformer")
	cmdArgs := append([]string{"run", "--offline", "--no-sync", "--project", envDir, "python"}, args...)
	cmd := exec.Command("uv", cmdArgs...)
	var cleanEnv []string
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "VIRTUAL_ENV=") {
			continue
		}
		cleanEnv = append(cleanEnv, kv)
	}
	cleanEnv = append(cleanEnv, "UV_LINK_MODE=copy")
	cmd.Env = cleanEnv
	return cmd
}

func TestEditDistanceTieBreakAndCounts(t *testing.T) {
	// Exact match
	r := metrics.EditDistanceAlign([]string{"a", "b", "c"}, []string{"a", "b", "c"})
	if r.NRef != 3 || r.Cor != 3 || r.Sub != 0 || r.Del != 0 || r.Ins != 0 {
		t.Fatalf("unexpected exact match result: %+v", r)
	}

	// Substitution + deletion + insertion
	r = metrics.EditDistanceAlign([]string{"北", "京", "大", "学"}, []string{"北", "金", "大", "很", "学"})
	if r.NRef != 4 || r.Cor != 3 || r.Sub != 1 || r.Del != 0 || r.Ins != 1 {
		t.Fatalf("unexpected edit counts: %+v", r)
	}

	// Tie-break check matching CopyNE compute-wer.py: del < ins < sub
	// Ref=["A","B"], Hyp=["B","A"] -> edit distance 2; optimal choices include (sub,sub) or (del,cor,ins).
	// Because del < ins < sub in DP forward pass:
	// cell (1,1): del(2), ins(2), sub(1) -> sub
	// cell (2,2): del from (1,2)=1+1=2 (cost 2), ins from (2,1)=1+1=2, sub from (1,1)=1+1=2 -> del wins tie!
	rTie := metrics.EditDistanceAlign([]string{"A", "B"}, []string{"B", "A"})
	if rTie.Sub+rTie.Del+rTie.Ins != 2 {
		t.Fatalf("expected distance 2, got %+v", rTie)
	}
	if rTie.Del != 1 || rTie.Ins != 1 || rTie.Cor != 1 || rTie.Sub != 0 {
		t.Fatalf("expected CopyNE del-priority tie-break (C=1,S=0,D=1,I=1), got %+v", rTie)
	}
}

func TestNEVsUnbiasedIsolationAndConservation(t *testing.T) {
	items := []iox.DatasetItem{
		{
			Key: "u1",
			Txt: "我爱北京天安门广场",
			// "北京"(2..3), "天安门"(4..6)
			NeLst: []iox.NESpan{
				{Type: "GPE", Start: 2, End: 3},
				{Type: "FAC", Start: 4, End: 6},
			},
		},
		{
			Key: "u2",
			Txt: "马云创立了阿里巴巴集团",
			// "马云"(0..1), "阿里巴巴"(5..8)
			NeLst: []iox.NESpan{
				{Type: "PER", Start: 0, End: 1},
				{Type: "ORG", Start: 5, End: 8},
			},
		},
	}

	// Case 1: Errors strictly inside NE, zero errors in unbiased text
	predsNEOnly := map[string]string{
		"u1": "我爱南京天安们广场", // "北"->"南" (NE-S=1), "门"->"们" (NE-S=1)
		"u2": "马元创立了阿里巴吧集团", // "云"->"元" (NE-S=1), "巴"->"吧" (NE-S=1)
	}
	res1, err := metrics.EvaluatePredictions(items, predsNEOnly, metrics.EvalOptions{
		NormalizeNumbers: true,
		MinNELen:         1,
		ComputeWER:       true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res1.US != 0 || res1.UD != 0 || res1.UI != 0 || res1.UCER != 0.0 {
		t.Fatalf("NE errors leaked into U metrics: %+v", res1)
	}
	if res1.NES != 4 || res1.NED != 0 || res1.NEI != 0 || res1.NEN != 11 {
		t.Fatalf("unexpected NE counts: S=%d D=%d I=%d N=%d", res1.NES, res1.NED, res1.NEI, res1.NEN)
	}
	if res1.NEN+res1.UN != res1.TotalN {
		t.Fatalf("N conservation violated: ne_n(%d) + u_n(%d) != total_n(%d)", res1.NEN, res1.UN, res1.TotalN)
	}
	if (res1.NES+res1.NED+res1.NEI)+(res1.US+res1.UD+res1.UI) != (res1.TotalS + res1.TotalD + res1.TotalI) {
		t.Fatalf("error conservation violated: %+v", res1)
	}
	if res1.NERecall != 0.0 {
		t.Fatalf("expected 0%% NE recall, got %.4f", res1.NERecall)
	}

	// Case 2: Errors strictly in unbiased text, zero errors in NE
	predsUOnly := map[string]string{
		"u1": "你爱北京天安门光场", // "我"->"你" (U-S=1), "广"->"光" (U-S=1)
		"u2": "马云创力阿里巴巴鸡团", // "立"->"力" (U-S=1), "了" deleted (U-D=1), "集"->"鸡" (U-S=1)
	}
	res2, err := metrics.EvaluatePredictions(items, predsUOnly, metrics.EvalOptions{
		NormalizeNumbers: true,
		MinNELen:         1,
		ComputeWER:       true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res2.NES != 0 || res2.NED != 0 || res2.NEI != 0 || res2.NECER != 0.0 || res2.NERecall != 100.0 {
		t.Fatalf("U errors leaked into NE metrics: %+v", res2)
	}
	if res2.US != 4 || res2.UD != 1 || res2.UI != 0 {
		t.Fatalf("unexpected U counts: S=%d D=%d I=%d", res2.US, res2.UD, res2.UI)
	}
	if res2.NEN+res2.UN != res2.TotalN {
		t.Fatalf("N conservation violated: %d + %d != %d", res2.NEN, res2.UN, res2.TotalN)
	}
	if res2.ByEntityType["PER"].Count != 1 || res2.ByEntityType["PER"].Recalled != 1 {
		t.Fatalf("unexpected ByEntityType: %+v", res2.ByEntityType)
	}
}

func TestDuplicateNERecallPositionAware(t *testing.T) {
	items := []iox.DatasetItem{
		{
			Key: "dup1",
			Txt: "北京欢迎北京客人",
			NeLst: []iox.NESpan{
				{Type: "GPE", Start: 0, End: 1}, // first 北京
				{Type: "GPE", Start: 4, End: 5}, // second 北京
			},
		},
	}
	// First occurrence correct, second substituted ("北金")
	preds := map[string]string{"dup1": "北京欢迎北金客人"}
	res, err := metrics.EvaluatePredictions(items, preds, metrics.EvalOptions{
		NormalizeNumbers: true,
		MinNELen:         1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.NERecall != 50.0 {
		t.Fatalf("expected position-aware NE-Recall=50.0%%, got %.4f%%", res.NERecall)
	}
	if res.NERecallSubstring != 100.0 {
		t.Fatalf("expected substring NE-Recall=100.0%%, got %.4f%%", res.NERecallSubstring)
	}
	if res.NERecalledCount != 1 || res.NETotalCount != 2 {
		t.Fatalf("expected 1/2 recalled, got %d/%d", res.NERecalledCount, res.NETotalCount)
	}
}

func TestInsertionInsideNEAndEmptyPrediction(t *testing.T) {
	items := []iox.DatasetItem{
		{
			Key: "ins1",
			Txt: "在天安门合影",
			NeLst: []iox.NESpan{
				{Type: "FAC", Start: 1, End: 3}, // 天安门
			},
		},
		{
			Key: "emp1",
			Txt: "去上海玩",
			NeLst: []iox.NESpan{
				{Type: "GPE", Start: 1, End: 2}, // 上海
			},
		},
	}
	preds := map[string]string{
		"ins1": "在天大安门合影", // insertion "大" inside NE span
		"emp1": "",        // total deletion
	}
	res, err := metrics.EvaluatePredictions(items, preds, metrics.EvalOptions{
		NormalizeNumbers: true,
		MinNELen:         1,
	})
	if err != nil {
		t.Fatal(err)
	}
	// ins1: NE has I=1, N=3; U has N=3, 0 errs.
	// emp1: NE has D=2, N=2; U has D=2, N=2.
	if res.NEI != 1 || res.NED != 2 || res.NES != 0 || res.NEN != 5 {
		t.Fatalf("unexpected NE counts: S=%d D=%d I=%d N=%d", res.NES, res.NED, res.NEI, res.NEN)
	}
	if res.UI != 0 || res.UD != 2 || res.US != 0 || res.UN != 5 {
		t.Fatalf("unexpected U counts: S=%d D=%d I=%d N=%d", res.US, res.UD, res.UI, res.UN)
	}
	if res.NERecall != 0.0 {
		t.Fatalf("expected 0%% recall when insertion inside NE and empty pred, got %.4f", res.NERecall)
	}
}

func TestChineseNumeralAndWidthNormalization(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"增长4%", "增长百分之四"},
		{"增长4.5%", "增长百分之四点五"},
		{"达到167亿元", "达到一百六十七亿元"},
		{"2022年北京冬奥会", "二零二二年北京冬奥会"},
		{"03年夏天", "零三年夏天"},
		{"涨幅3.5倍", "涨幅三点五倍"},
		{"10005元", "一万零五元"},
		{"100000005", "一亿零五"},
		{"100050000", "一亿零五万"},
		{"15个人", "十五个人"},
		{"编号007", "编号零零七"},
	}
	for _, tc := range cases {
		got := textnorm.NormalizeChineseNumbers(tc.in)
		if got != tc.want {
			t.Errorf("NormalizeChineseNumbers(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	// Fullwidth ASCII + punctuation + angle tag stripping
	toks := textnorm.CharacterizeTokens("４ｋ电视，真棒！<UNK>", true, false, true)
	wantToks := []string{"四", "K", "电", "视", "真", "棒"}
	if strings.Join(toks, "|") != strings.Join(wantToks, "|") {
		t.Fatalf("CharacterizeTokens got %v, want %v", toks, wantToks)
	}

	// Verify StrictNoTN catches TN differences
	items := []iox.DatasetItem{
		{
			Key:   "tn1",
			Txt:   "二零二二年四月增长百分之四",
			NeLst: []iox.NESpan{{Type: "DATE", Start: 0, End: 4}},
		},
	}
	preds := map[string]string{"tn1": "2022年4月增长4%"}
	res, err := metrics.EvaluatePredictions(items, preds, metrics.EvalOptions{
		NormalizeNumbers:  true,
		MinNELen:          1,
		ComputeWER:        true,
		IncludeStrictNoTN: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.CER != 0.0 || res.NECER != 0.0 || res.UCER != 0.0 {
		t.Fatalf("expected 0%% CER with TN enabled, got CER=%.2f NE-CER=%.2f U-CER=%.2f", res.CER, res.NECER, res.UCER)
	}
	if res.StrictNoTN == nil || res.StrictNoTN.CER == 0.0 {
		t.Fatalf("expected non-zero StrictNoTN CER, got %+v", res.StrictNoTN)
	}
}

func TestEnglishWERAndChineseWordSegmenter(t *testing.T) {
	// English whitespace language WER + NE-WER
	enItems := []iox.DatasetItem{
		{
			Key: "en1",
			Txt: "Welcome to New York City today",
			// "New York City" = rune indices 11..23
			NeLst: []iox.NESpan{{Type: "GPE", Start: 11, End: 23}},
		},
	}
	enPreds := map[string]string{"en1": "welcome to new york city tomorrow"}
	enRes, err := metrics.EvaluatePredictions(enItems, enPreds, metrics.EvalOptions{
		NormalizeNumbers: false,
		CaseSensitive:    false,
		MinNELen:         1,
		ComputeWER:       true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if enRes.NEWER == nil || enRes.UWER == nil {
		t.Fatal("expected WER fields populated")
	}
	if *enRes.NEWER != 0.0 {
		t.Fatalf("expected English NE-WER=0.0, got %.4f", *enRes.NEWER)
	}
	// U words: "WELCOME", "TO", "TODAY" (3 words), 1 sub ("TODAY"->"TOMORROW") -> 33.3333%
	if math.Abs(*enRes.UWER-33.3333) > 0.01 {
		t.Fatalf("expected English U-WER=33.3333, got %.4f", *enRes.UWER)
	}

	// Chinese NE-preserving word segmentation
	seg, err := textnorm.NewWordSegmenter([]string{"中科院自动化所"})
	if err != nil {
		t.Fatal(err)
	}
	refWords, neWordSpans := seg.SegmentReferenceWithNESpans(
		"我在中科院自动化所工作",
		[]iox.NESpan{{Type: "ORG", Start: 2, End: 8}},
		false,
		1,
	)
	if len(neWordSpans) != 1 {
		t.Fatalf("expected 1 NE word span, got %+v", neWordSpans)
	}
	if refWords[neWordSpans[0].Start] != "中科院自动化所" {
		t.Fatalf("NE word not preserved atomically: words=%v spans=%v", refWords, neWordSpans)
	}
	hypWords := seg.SegmentHypothesis("我在中科院自动化所工作", false, true, false)
	if strings.Join(hypWords, "|") != strings.Join(refWords, "|") {
		t.Fatalf("hypothesis words %v != reference words %v", hypWords, refWords)
	}
}

func TestCopyNEParity(t *testing.T) {
	root := repoRoot(t)
	datasetPath := filepath.Join(root, "data_to_upload", "aishell_dataset", "test-ne.json")
	computeWerPy := filepath.Join(root, "third_party", "CopyNE", "tools", "compute-wer.py")
	buildNePy := filepath.Join(root, "third_party", "CopyNE", "build_file_for_ne_cer.py")

	for _, p := range []string{datasetPath, computeWerPy, buildNePy} {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("missing parity fixture %s: %v", p, err)
		}
	}

	allItems, err := iox.LoadDatasetJSONL(datasetPath)
	if err != nil {
		t.Fatal(err)
	}
	items := allItems[:40]

	tmpDir := t.TempDir()
	refTxt := filepath.Join(tmpDir, "ref.txt")
	hypTxt := filepath.Join(tmpDir, "hyp.txt")
	subsetJSON := filepath.Join(tmpDir, "subset.json")

	// Write subset JSON + ref.txt + synthetic perturbed hyp.txt (subs, dels, ins, empty, exact)
	var refBuf, hypBuf strings.Builder
	preds := make(map[string]string, len(items))
	rawLines, err := os.ReadFile(datasetPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(rawLines)), "\n")
	if err := os.WriteFile(subsetJSON, []byte(strings.Join(lines[:40], "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	for idx, it := range items {
		runes := []rune(it.Txt)
		var pred string
		switch idx % 5 {
		case 0:
			pred = it.Txt // exact
		case 1:
			// substitute first and middle rune
			cp := append([]rune(nil), runes...)
			if len(cp) > 0 {
				cp[0] = '测'
			}
			if len(cp) > 3 {
				cp[len(cp)/2] = '试'
			}
			pred = string(cp)
		case 2:
			// delete 2 chars inside middle
			if len(runes) > 4 {
				pred = string(runes[:2]) + string(runes[4:])
			} else {
				pred = string(runes[:1])
			}
		case 3:
			// insert extra chars inside utterance
			if len(runes) > 3 {
				pred = string(runes[:3]) + "啊哦" + string(runes[3:])
			} else {
				pred = it.Txt + "啊"
			}
		case 4:
			// drop tail or empty
			if idx == 39 {
				pred = ""
			} else if len(runes) > 2 {
				pred = string(runes[:len(runes)-2])
			} else {
				pred = ""
			}
		}
		preds[it.Key] = pred
		fmt.Fprintf(&refBuf, "%s %s\n", it.Key, it.Txt)
		fmt.Fprintf(&hypBuf, "%s %s\n", it.Key, pred)
	}
	if err := os.WriteFile(refTxt, []byte(refBuf.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(hypTxt, []byte(hypBuf.String()), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. Run official CopyNE compute-wer.py (overall alignment)
	cerPath := filepath.Join(tmpDir, "cer.txt")
	cmd1 := uvPythonCmd(t, root, computeWerPy, "--char=1", "--v=1", "--padding-symbol=underline", refTxt, hypTxt)
	cerOut, err := cmd1.CombinedOutput()
	if err != nil {
		t.Fatalf("compute-wer.py failed: %v\n%s", err, string(cerOut))
	}
	if err := os.WriteFile(cerPath, cerOut, 0o644); err != nil {
		t.Fatal(err)
	}

	// Strip footer cleanly at "====================" (avoiding upstream head -n -7 bug)
	cerStr := string(cerOut)
	divIdx := strings.Index(cerStr, "====================")
	if divIdx < 0 {
		t.Fatalf("missing divider in compute-wer.py output:\n%s", cerStr)
	}
	alignBody := strings.TrimRight(cerStr[:divIdx], "\n") + "\n\n"
	alignBodyPath := filepath.Join(tmpDir, "cer_body.txt")
	if err := os.WriteFile(alignBodyPath, []byte(alignBody), 0o644); err != nil {
		t.Fatal(err)
	}

	// 2. Run official CopyNE build_file_for_ne_cer.py (writes ne_gold.text & ne_pred.text in cwd)
	cmd2 := uvPythonCmd(t, root, buildNePy, subsetJSON, alignBodyPath)
	cmd2.Dir = tmpDir
	if out2, err := cmd2.CombinedOutput(); err != nil {
		t.Fatalf("build_file_for_ne_cer.py failed: %v\n%s", err, string(out2))
	}
	neRef := filepath.Join(tmpDir, "ne_gold.text")
	neHyp := filepath.Join(tmpDir, "ne_pred.text")

	// 3. Run official CopyNE compute-wer.py on extracted NE pairs
	cmd3 := uvPythonCmd(t, root, computeWerPy, "--char=1", "--v=1", neRef, neHyp)
	neCerOut, err := cmd3.CombinedOutput()
	if err != nil {
		t.Fatalf("NE compute-wer.py failed: %v\n%s", err, string(neCerOut))
	}

	parseOverall := func(text string) (pct float64, n, c, s, d, ins int) {
		re := regexp.MustCompile(`Overall -> ([0-9.]+)\s*%\s+N=(\d+)\s+C=(\d+)\s+S=(\d+)\s+D=(\d+)\s+I=(\d+)`)
		m := re.FindStringSubmatch(text)
		if len(m) < 7 {
			t.Fatalf("failed to parse compute-wer.py summary:\n%s", text)
		}
		pct, _ = strconv.ParseFloat(m[1], 64)
		n, _ = strconv.Atoi(m[2])
		c, _ = strconv.Atoi(m[3])
		s, _ = strconv.Atoi(m[4])
		d, _ = strconv.Atoi(m[5])
		ins, _ = strconv.Atoi(m[6])
		return
	}

	copyTotalPct, copyTotN, copyTotC, copyTotS, copyTotD, copyTotI := parseOverall(cerStr[divIdx:])
	copyNEPct, copyNEN, copyNEC, copyNES, copyNED, copyNEI := parseOverall(string(neCerOut))

	// 4. Evaluate with our Go metrics engine (StrictNoTN mode matches CopyNE verbatim)
	goRes, err := metrics.EvaluatePredictions(items, preds, metrics.EvalOptions{
		NormalizeNumbers: false,
		CaseSensitive:    false,
		MinNELen:         1,
		ComputeWER:       false,
	})
	if err != nil {
		t.Fatal(err)
	}

	if goRes.TotalN != copyTotN || goRes.TotalC != copyTotC || goRes.TotalS != copyTotS || goRes.TotalD != copyTotD || goRes.TotalI != copyTotI {
		t.Fatalf("Total counts mismatch: Go(N=%d C=%d S=%d D=%d I=%d) != CopyNE(N=%d C=%d S=%d D=%d I=%d)",
			goRes.TotalN, goRes.TotalC, goRes.TotalS, goRes.TotalD, goRes.TotalI,
			copyTotN, copyTotC, copyTotS, copyTotD, copyTotI)
	}
	if goRes.NEN != copyNEN || goRes.NEC != copyNEC || goRes.NES != copyNES || goRes.NED != copyNED || goRes.NEI != copyNEI {
		t.Fatalf("NE counts mismatch: Go(N=%d C=%d S=%d D=%d I=%d) != CopyNE(N=%d C=%d S=%d D=%d I=%d)",
			goRes.NEN, goRes.NEC, goRes.NES, goRes.NED, goRes.NEI,
			copyNEN, copyNEC, copyNES, copyNED, copyNEI)
	}
	if math.Abs(iox.RoundTo(goRes.CER, 2)-copyTotalPct) > 0.001 {
		t.Fatalf("Total CER mismatch: Go=%.4f CopyNE=%.2f", goRes.CER, copyTotalPct)
	}
	if math.Abs(iox.RoundTo(goRes.NECER, 2)-copyNEPct) > 0.001 {
		t.Fatalf("NE-CER mismatch: Go=%.4f CopyNE=%.2f", goRes.NECER, copyNEPct)
	}
	t.Logf("Exact CopyNE parity verified on 40 test-ne.json utts: Total N=%d S=%d D=%d I=%d (CER=%.2f%%), NE N=%d S=%d D=%d I=%d (NE-CER=%.2f%%)",
		goRes.TotalN, goRes.TotalS, goRes.TotalD, goRes.TotalI, goRes.CER,
		goRes.NEN, goRes.NES, goRes.NED, goRes.NEI, goRes.NECER)
}

func TestAggregationMarkdownAndCSV(t *testing.T) {
	splitDir := t.TempDir()

	// Populate one completed run dir (zipformer_online_online_mode)
	runDir := filepath.Join(splitDir, "zipformer_online_online_mode")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := iox.WriteASRFile(filepath.Join(runDir, "pred.asr"), []iox.ASRPrediction{{Key: "k1", Text: "北京"}}); err != nil {
		t.Fatal(err)
	}
	w, nw, uw := 2.5, 1.0, 3.0
	evalRes := metrics.EvalResult{
		EvaluatedUtterances: 10,
		CER:                 1.5,
		NECER:               0.5,
		UCER:                2.0,
		WER:                 &w,
		NEWER:               &nw,
		UWER:                &uw,
		NERecall:            98.5,
		NES:                 1,
		NED:                 0,
		NEI:                 0,
		NEN:                 200,
		US:                  5,
		UD:                  1,
		UI:                  0,
		UN:                  300,
	}
	if err := iox.WriteJSON(filepath.Join(runDir, "metrics.json"), evalRes); err != nil {
		t.Fatal(err)
	}
	delay := 125.5
	timing := iox.TimingSummary{
		Model:             "Zipformer-online-transducer (online pre-trained)",
		ASRFile:           filepath.Join(runDir, "pred.asr"),
		ASRDir:            runDir,
		NumUtterances:     10,
		TotalAudioSec:     50.0,
		ProcessingTimeSec: 2.5,
		RTF:               0.05,
		DelayMs:           &delay,
	}
	if err := iox.WriteJSON(filepath.Join(runDir, "timing.json"), timing); err != nil {
		t.Fatal(err)
	}

	arts, err := aggregate.SaveSummaryArtifacts(splitDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(arts.Rows) != 4 {
		t.Fatalf("expected 4 rows, got %d", len(arts.Rows))
	}

	mdBytes, err := os.ReadFile(arts.Markdown)
	if err != nil {
		t.Fatal(err)
	}
	md := string(mdBytes)
	wantHeader := `| model | NE-CER \| NE-WER | U-CER \| U-WER | NE-S \| U-S | NE-D \| U-D | NE-I \| U-I | NE-N \| U-N | NE-Recall | Delay (ms) | Processing time (s) | RTF | .asr dir |`
	if !strings.Contains(md, wantHeader) {
		t.Fatalf("summary.md missing exact requirement.md header.\nGot:\n%s", md)
	}
	for _, spec := range aggregate.BenchmarkModels {
		if !strings.Contains(md, "| "+spec.DisplayName+" |") {
			t.Fatalf("summary.md missing model row: %s", spec.DisplayName)
		}
	}
	if !strings.Contains(md, `0.50% \| 1.00%`) || !strings.Contains(md, `98.50%`) || !strings.Contains(md, `125.5`) {
		t.Fatalf("summary.md missing rendered numeric values:\n%s", md)
	}

	// Verify RFC 4180 CSV parses cleanly with header + 4 rows
	csvBytes, err := os.ReadFile(arts.CSV)
	if err != nil {
		t.Fatal(err)
	}
	recs, err := csv.NewReader(bytes.NewReader(csvBytes)).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(recs) != 5 {
		t.Fatalf("expected 5 CSV lines (header + 4 models), got %d", len(recs))
	}
}

func TestComputeDelayMetricsAlgoAndE2ELag(t *testing.T) {
	items := []iox.DatasetItem{
		{
			Key: "u1",
			Txt: "我爱北京天安门",
			NeLst: []iox.NESpan{
				{Type: "GPE", Start: 2, End: 3},
			},
		},
	}
	// Prediction matches "我爱北京" committed at t=4.0s (wall=4.3s) and "天安门" at t=4.5s (wall=4.8s), plus spurious NE "上海"
	preds := map[string]string{"u1": "我爱北京天安门上海"}
	traces := map[string]iox.CommitTrace{
		"u1": {
			Key:                 "u1",
			Prediction:          "我爱北京天安门上海",
			DurationS:           4.5,
			ChunkMs:             2000.0,
			HoldTokens:          3,
			StableUpdates:       2,
			NChunks:             3,
			RevisedTokens:       2,
			FinalFlushChars:     5,
			TotalCommittedChars: 9,
			Commits: []iox.CommitEvent{
				{ReceivedS: 4.0, WallCommitS: 4.3, CharStart: 0, CharEnd: 4, Text: "我爱北京", IsFinal: false},
				{ReceivedS: 4.5, WallCommitS: 4.8, CharStart: 4, CharEnd: 9, Text: "天安门上海", IsFinal: true},
			},
		},
	}
	timestamps := map[string]iox.CharTimestampEntry{
		"u1": {
			RefNorm:   "我爱北京天安门",
			DurationS: 4.5,
			CharEndS:  []float64{0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5},
		},
	}
	dm := metrics.ComputeDelayMetrics(items, preds, traces, timestamps, []string{"北京", "上海"}, true)
	if dm == nil {
		t.Fatal("expected non-nil DelayMetrics")
	}
	if dm.AlignedChars != 7 {
		t.Fatalf("expected 7 aligned chars, got %d", dm.AlignedChars)
	}
	// Algo lags: [3.5, 3.0, 2.5, 2.0, 2.0, 1.5, 1.0]s -> mean = 15.5/7 = 2.2142857s = 2214.29ms
	// E2E lags: each +300ms -> mean = 2514.29ms
	if math.Abs(*dm.AlgoCommitLagMeanMs-2214.29) > 0.05 {
		t.Fatalf("unexpected AlgoCommitLagMeanMs: %.2f", *dm.AlgoCommitLagMeanMs)
	}
	if math.Abs(*dm.E2ECommitLagMeanMs-2514.29) > 0.05 {
		t.Fatalf("unexpected E2ECommitLagMeanMs: %.2f", *dm.E2ECommitLagMeanMs)
	}
	if *dm.E2ECommitLagMeanMs < *dm.AlgoCommitLagMeanMs {
		t.Fatalf("E2E lag %.2f must be >= Algo lag %.2f", *dm.E2ECommitLagMeanMs, *dm.AlgoCommitLagMeanMs)
	}
	if dm.SpuriousNEAudioPct != 100.0 || dm.SpuriousNEAvgCount != 1.0 {
		t.Fatalf("expected spurious NE '上海' detected (100%%, 1.0), got %.2f%% %.2f", dm.SpuriousNEAudioPct, dm.SpuriousNEAvgCount)
	}
	if dm.MeanRevisions != 2.0 {
		t.Fatalf("expected MeanRevisions=2.0, got %.2f", dm.MeanRevisions)
	}
}

func TestNoPassInRemainingPythonExceptBlocks(t *testing.T) {
	root := repoRoot(t)
	script := `
import ast, pathlib, sys
root = pathlib.Path(sys.argv[1])
files = (
    list((root / "src" / "bench_asr").glob("*.py"))
    + list((root / "runners").glob("*.py"))
    + list((root / "scripts").glob("*.py"))
)
violations = []
for p in files:
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            for stmt in node.body:
                if isinstance(stmt, ast.Pass):
                    violations.append(f"{p}:{stmt.lineno}")
if violations:
    print("Found pass in except:", violations)
    sys.exit(1)
print(f"Checked {len(files)} Python files: 0 pass-in-except violations")
`
	cmd := uvPythonCmd(t, root, "-c", script, root)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("Python AST check failed: %v\n%s", err, string(out))
	}
	t.Log(strings.TrimSpace(string(out)))
}

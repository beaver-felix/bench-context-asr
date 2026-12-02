package metrics

import (
	"fmt"
	"runtime"
	"sort"
	"strings"
	"sync"

	"bench-context-asr/internal/iox"
	"bench-context-asr/internal/textnorm"
)

const (
	opNon uint8 = 0
	opDel uint8 = 1
	opIns uint8 = 2
	opCor uint8 = 3
	opSub uint8 = 4
)

type AlignmentResult struct {
	AlignedLab []string
	AlignedRec []string
	Ops        []uint8
	NRef       int
	Cor        int
	Sub        int
	Del        int
	Ins        int
}

type Counts struct {
	N int `json:"n"`
	C int `json:"c"`
	S int `json:"s"`
	D int `json:"d"`
	I int `json:"i"`
}

func (c *Counts) Add(o Counts) {
	c.N += o.N
	c.C += o.C
	c.S += o.S
	c.D += o.D
	c.I += o.I
}

type EntityTypeMetrics struct {
	Count    int     `json:"count"`
	Recalled int     `json:"recalled"`
	NERecall float64 `json:"ne_recall"`
	NECER    float64 `json:"ne_cer"`
	N        int     `json:"n"`
	S        int     `json:"s"`
	D        int     `json:"d"`
	I        int     `json:"i"`
}

type WordCounts struct {
	NE    Counts `json:"ne"`
	U     Counts `json:"u"`
	Total Counts `json:"total"`
}

type StrictMetrics struct {
	CER      float64  `json:"cer"`
	NECER    float64  `json:"ne_cer"`
	UCER     float64  `json:"u_cer"`
	WER      *float64 `json:"wer,omitempty"`
	NEWER    *float64 `json:"ne_wer,omitempty"`
	UWER     *float64 `json:"u_wer,omitempty"`
	NERecall float64  `json:"ne_recall"`
	NES      int      `json:"ne_s"`
	NED      int      `json:"ne_d"`
	NEI      int      `json:"ne_i"`
	NEN      int      `json:"ne_n"`
	US       int      `json:"u_s"`
	UD       int      `json:"u_d"`
	UI       int      `json:"u_i"`
	UN       int      `json:"u_n"`
}

type DelayMetrics struct {
	AlgoCommitLagMeanMs *float64 `json:"algo_commit_lag_mean_ms"`
	AlgoCommitLagP50Ms  *float64 `json:"algo_commit_lag_p50_ms"`
	AlgoCommitLagP95Ms  *float64 `json:"algo_commit_lag_p95_ms"`
	E2ECommitLagMeanMs  *float64 `json:"e2e_commit_lag_mean_ms"`
	E2ECommitLagP50Ms   *float64 `json:"e2e_commit_lag_p50_ms"`
	E2ECommitLagP95Ms   *float64 `json:"e2e_commit_lag_p95_ms"`
	AlignedChars        int      `json:"aligned_chars"`
	TracedUtterances    int      `json:"traced_utterances"`
	MeanRevisions       float64  `json:"mean_revisions"`
	UncommittedFlushPct float64  `json:"uncommitted_flush_pct"`
	SpuriousNEAudioPct  float64  `json:"spurious_ne_audio_pct"`
	SpuriousNEAvgCount  float64  `json:"spurious_ne_avg_count"`
}

type EvalResult struct {
	Dataset             string                       `json:"dataset,omitempty"`
	ASRFile             string                       `json:"asr_file,omitempty"`
	EvaluatedUtterances int                          `json:"evaluated_utterances"`
	MissingUtterances   int                          `json:"missing_utterances"`
	NormalizeNumbers    bool                         `json:"normalize_numbers"`
	CaseSensitive       bool                         `json:"case_sensitive"`
	MinNELen            int                          `json:"min_ne_len"`
	CER                 float64                      `json:"cer"`
	NECER               float64                      `json:"ne_cer"`
	UCER                float64                      `json:"u_cer"`
	WER                 *float64                     `json:"wer"`
	NEWER               *float64                     `json:"ne_wer"`
	UWER                *float64                     `json:"u_wer"`
	NERecall            float64                      `json:"ne_recall"`
	NERecallSubstring   float64                      `json:"ne_recall_substring"`
	NERecalledCount     int                          `json:"ne_recalled_count"`
	NETotalCount        int                          `json:"ne_total_count"`
	NES                 int                          `json:"ne_s"`
	NED                 int                          `json:"ne_d"`
	NEI                 int                          `json:"ne_i"`
	NEN                 int                          `json:"ne_n"`
	NEC                 int                          `json:"ne_c"`
	US                  int                          `json:"u_s"`
	UD                  int                          `json:"u_d"`
	UI                  int                          `json:"u_i"`
	UN                  int                          `json:"u_n"`
	UC                  int                          `json:"u_c"`
	TotalS              int                          `json:"total_s"`
	TotalD              int                          `json:"total_d"`
	TotalI              int                          `json:"total_i"`
	TotalN              int                          `json:"total_n"`
	TotalC              int                          `json:"total_c"`
	WordCounts          *WordCounts                  `json:"word_counts"`
	ByEntityType        map[string]EntityTypeMetrics `json:"by_entity_type"`
	Delay               *DelayMetrics                `json:"delay_metrics,omitempty"`
	StrictNoTN          *StrictMetrics               `json:"strict_no_tn,omitempty"`
}

type EvalOptions struct {
	NEVocab           []string
	NormalizeNumbers  bool
	CaseSensitive     bool
	MinNELen          int
	ComputeWER        bool
	IncludeStrictNoTN bool
	CommitTracePath   string
	TimestampsPath    string
}

// EditDistanceAlign computes exact minimum edit distance matching CopyNE/tools/compute-wer.py
// (unit costs cor=0, sub=1, del=1, ins=1; tie-break priority del < ins < cor/sub).
func EditDistanceAlign(lab, rec []string) AlignmentResult {
	m := len(lab)
	n := len(rec)
	stride := n + 1

	dist := make([]int, (m+1)*stride)
	ops := make([]uint8, (m+1)*stride)

	for i := 1; i <= m; i++ {
		dist[i*stride] = i
		ops[i*stride] = opDel
	}
	for j := 1; j <= n; j++ {
		dist[j] = j
		ops[j] = opIns
	}

	for i := 1; i <= m; i++ {
		labTok := lab[i-1]
		prevRow := (i - 1) * stride
		currRow := i * stride
		for j := 1; j <= n; j++ {
			// 1. deletion
			bestD := dist[prevRow+j] + 1
			bestOp := opDel
			// 2. insertion
			dIns := dist[currRow+j-1] + 1
			if dIns < bestD {
				bestD = dIns
				bestOp = opIns
			}
			// 3. match / substitution
			var dDiag int
			var diagOp uint8
			if labTok == rec[j-1] {
				dDiag = dist[prevRow+j-1]
				diagOp = opCor
			} else {
				dDiag = dist[prevRow+j-1] + 1
				diagOp = opSub
			}
			if dDiag < bestD {
				bestD = dDiag
				bestOp = diagOp
			}
			dist[currRow+j] = bestD
			ops[currRow+j] = bestOp
		}
	}

	alignedLab := make([]string, 0, m+n)
	alignedRec := make([]string, 0, m+n)
	pathOps := make([]uint8, 0, m+n)
	cor, sub, del_, ins := 0, 0, 0, 0

	i, j := m, n
	for i > 0 || j > 0 {
		cur := ops[i*stride+j]
		switch cur {
		case opCor:
			alignedLab = append(alignedLab, lab[i-1])
			alignedRec = append(alignedRec, rec[j-1])
			pathOps = append(pathOps, opCor)
			cor++
			i--
			j--
		case opSub:
			alignedLab = append(alignedLab, lab[i-1])
			alignedRec = append(alignedRec, rec[j-1])
			pathOps = append(pathOps, opSub)
			sub++
			i--
			j--
		case opDel:
			alignedLab = append(alignedLab, lab[i-1])
			alignedRec = append(alignedRec, "")
			pathOps = append(pathOps, opDel)
			del_++
			i--
		case opIns:
			alignedLab = append(alignedLab, "")
			alignedRec = append(alignedRec, rec[j-1])
			pathOps = append(pathOps, opIns)
			ins++
			j--
		default:
			i, j = 0, 0
		}
	}

	for l, r := 0, len(pathOps)-1; l < r; l, r = l+1, r-1 {
		alignedLab[l], alignedLab[r] = alignedLab[r], alignedLab[l]
		alignedRec[l], alignedRec[r] = alignedRec[r], alignedRec[l]
		pathOps[l], pathOps[r] = pathOps[r], pathOps[l]
	}

	return AlignmentResult{
		AlignedLab: alignedLab,
		AlignedRec: alignedRec,
		Ops:        pathOps,
		NRef:       m,
		Cor:        cor,
		Sub:        sub,
		Del:        del_,
		Ins:        ins,
	}
}

type neDetail struct {
	Type     string
	Gold     string
	Recalled bool
	Counts   Counts
}

type partitionResult struct {
	Total      Counts
	NE         Counts
	U          Counts
	NETotal    int
	NERecalled int
	Details    []neDetail
}

func partitionAlignment(refTokens, hypTokens []string, neSpans []iox.NESpan) (partitionResult, error) {
	align := EditDistanceAlign(refTokens, hypTokens)
	refToCol := make([]int, 0, len(refTokens))
	for col, rTok := range align.AlignedLab {
		if rTok != "" {
			refToCol = append(refToCol, col)
		}
	}
	if len(refToCol) != len(refTokens) {
		return partitionResult{}, fmt.Errorf("alignment invariant broken: mapped %d != %d", len(refToCol), len(refTokens))
	}

	inNECol := make([]bool, len(align.Ops))
	var out partitionResult
	out.Total = Counts{N: align.NRef, C: align.Cor, S: align.Sub, D: align.Del, I: align.Ins}

	for _, ne := range neSpans {
		colSt := refToCol[ne.Start]
		colEd := refToCol[ne.End]
		for col := colSt; col <= colEd; col++ {
			inNECol[col] = true
		}

		goldNE := refTokens[ne.Start : ne.End+1]
		predNE := make([]string, 0, colEd-colSt+1)
		for col := colSt; col <= colEd; col++ {
			if align.AlignedRec[col] != "" {
				predNE = append(predNE, align.AlignedRec[col])
			}
		}

		// Exact CopyNE compute-necer.sh computation: run EditDistanceAlign on (goldNE, predNE).
		sub := EditDistanceAlign(goldNE, predNE)
		subCnt := Counts{N: sub.NRef, C: sub.Cor, S: sub.Sub, D: sub.Del, I: sub.Ins}
		out.NE.Add(subCnt)

		recalled := slicesEqual(goldNE, predNE)
		out.NETotal++
		if recalled {
			out.NERecalled++
		}
		out.Details = append(out.Details, neDetail{
			Type:     ne.Type,
			Gold:     strings.Join(goldNE, ""),
			Recalled: recalled,
			Counts:   subCnt,
		})
	}

	for col, op := range align.Ops {
		if inNECol[col] {
			continue
		}
		switch op {
		case opCor:
			out.U.C++
			out.U.N++
		case opSub:
			out.U.S++
			out.U.N++
		case opDel:
			out.U.D++
			out.U.N++
		case opIns:
			out.U.I++
		}
	}
	return out, nil
}

func slicesEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func ratePct(c Counts) float64 {
	if c.N <= 0 {
		return 0.0
	}
	return float64(c.S+c.D+c.I) * 100.0 / float64(c.N)
}

func EvaluatePredictions(items []iox.DatasetItem, preds map[string]string, opts EvalOptions) (EvalResult, error) {
	if opts.MinNELen <= 0 {
		opts.MinNELen = 1
	}

	var seg *textnorm.WordSegmenter
	if opts.ComputeWER {
		// Pre-collect all reference NE strings + neVocab once so workers share an immutable read-only segmenter.
		allNEWords := make([]string, 0, len(opts.NEVocab)+len(items))
		allNEWords = append(allNEWords, opts.NEVocab...)
		for _, it := range items {
			if strings.ContainsRune(strings.TrimSpace(it.Txt), ' ') {
				continue
			}
			normRunes := []rune(textnorm.PreprocessText(it.Txt, false, opts.CaseSensitive, true))
			for _, ne := range it.NeLst {
				if ne.End-ne.Start+1 >= opts.MinNELen && ne.Start >= 0 && ne.End < len(normRunes) {
					allNEWords = append(allNEWords, string(normRunes[ne.Start:ne.End+1]))
				}
			}
		}
		var err error
		seg, err = textnorm.NewWordSegmenter(allNEWords)
		if err != nil {
			return EvalResult{}, err
		}
	}

	type typeBucket struct {
		count    int
		recalled int
		n, s, d  int
		i        int
	}
	type partialAcc struct {
		evalUtts   int
		missUtts   int
		charTot    Counts
		charNE     Counts
		charU      Counts
		wordTot    Counts
		wordNE     Counts
		wordU      Counts
		neTotal    int
		neRecalled int
		neSubstr   int
		byType     map[string]*typeBucket
		err        error
	}

	workers := runtime.NumCPU()
	if workers > len(items) {
		workers = len(items)
	}
	if workers < 1 {
		workers = 1
	}

	partials := make([]partialAcc, workers)
	chunkSize := (len(items) + workers - 1) / workers

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		lo := w * chunkSize
		hi := lo + chunkSize
		if hi > len(items) {
			hi = len(items)
		}
		if lo >= hi {
			continue
		}
		wg.Add(1)
		go func(workerIdx, start, end int) {
			defer wg.Done()
			acc := &partials[workerIdx]
			acc.byType = make(map[string]*typeBucket)
			for idx := start; idx < end; idx++ {
				it := items[idx]
				rawHyp, ok := preds[it.Key]
				if !ok {
					acc.missUtts++
					continue
				}
				acc.evalUtts++

				refChars, neCharSpans, err := textnorm.CharacterizeReferenceWithSpans(
					it.Txt, it.NeLst, opts.CaseSensitive, opts.MinNELen,
				)
				if err != nil {
					acc.err = err
					return
				}
				hypChars := textnorm.CharacterizeTokens(rawHyp, opts.NormalizeNumbers, opts.CaseSensitive, true)
				hypJoined := strings.Join(hypChars, "")

				cPart, err := partitionAlignment(refChars, hypChars, neCharSpans)
				if err != nil {
					acc.err = err
					return
				}
				acc.charTot.Add(cPart.Total)
				acc.charNE.Add(cPart.NE)
				acc.charU.Add(cPart.U)
				acc.neTotal += cPart.NETotal
				acc.neRecalled += cPart.NERecalled

				for _, det := range cPart.Details {
					b, exists := acc.byType[det.Type]
					if !exists {
						b = &typeBucket{}
						acc.byType[det.Type] = b
					}
					b.count++
					if det.Recalled {
						b.recalled++
					}
					b.n += det.Counts.N
					b.s += det.Counts.S
					b.d += det.Counts.D
					b.i += det.Counts.I
					if det.Gold != "" && strings.Contains(hypJoined, det.Gold) {
						acc.neSubstr++
					}
				}

				if seg != nil {
					isWS := strings.ContainsRune(strings.TrimSpace(it.Txt), ' ')
					refWords, neWordSpans := seg.SegmentReferenceWithNESpans(
						it.Txt, it.NeLst, opts.CaseSensitive, opts.MinNELen,
					)
					hypWords := seg.SegmentHypothesis(rawHyp, isWS, opts.NormalizeNumbers, opts.CaseSensitive)
					wPart, err := partitionAlignment(refWords, hypWords, neWordSpans)
					if err != nil {
						acc.err = err
						return
					}
					acc.wordTot.Add(wPart.Total)
					acc.wordNE.Add(wPart.NE)
					acc.wordU.Add(wPart.U)
				}
			}
		}(w, lo, hi)
	}
	wg.Wait()

	var charTot, charNE, charU, wordTot, wordNE, wordU Counts
	evalUtts, missUtts, neTotal, neRecalled, neSubstr := 0, 0, 0, 0, 0
	mergedTypes := make(map[string]*typeBucket)

	for _, p := range partials {
		if p.err != nil {
			return EvalResult{}, p.err
		}
		evalUtts += p.evalUtts
		missUtts += p.missUtts
		charTot.Add(p.charTot)
		charNE.Add(p.charNE)
		charU.Add(p.charU)
		wordTot.Add(p.wordTot)
		wordNE.Add(p.wordNE)
		wordU.Add(p.wordU)
		neTotal += p.neTotal
		neRecalled += p.neRecalled
		neSubstr += p.neSubstr
		for t, b := range p.byType {
			dst, ok := mergedTypes[t]
			if !ok {
				dst = &typeBucket{}
				mergedTypes[t] = dst
			}
			dst.count += b.count
			dst.recalled += b.recalled
			dst.n += b.n
			dst.s += b.s
			dst.d += b.d
			dst.i += b.i
		}
	}

	typeKeys := make([]string, 0, len(mergedTypes))
	for k := range mergedTypes {
		typeKeys = append(typeKeys, k)
	}
	sort.Strings(typeKeys)

	byTypeOut := make(map[string]EntityTypeMetrics, len(mergedTypes))
	for _, k := range typeKeys {
		b := mergedTypes[k]
		recPct := 0.0
		if b.count > 0 {
			recPct = float64(b.recalled) * 100.0 / float64(b.count)
		}
		byTypeOut[k] = EntityTypeMetrics{
			Count:    b.count,
			Recalled: b.recalled,
			NERecall: iox.RoundTo(recPct, 4),
			NECER:    iox.RoundTo(ratePct(Counts{N: b.n, S: b.s, D: b.d, I: b.i}), 4),
			N:        b.n,
			S:        b.s,
			D:        b.d,
			I:        b.i,
		}
	}

	neRecallPct := 0.0
	neSubstrPct := 0.0
	if neTotal > 0 {
		neRecallPct = float64(neRecalled) * 100.0 / float64(neTotal)
		neSubstrPct = float64(neSubstr) * 100.0 / float64(neTotal)
	}

	res := EvalResult{
		EvaluatedUtterances: evalUtts,
		MissingUtterances:   missUtts,
		NormalizeNumbers:    opts.NormalizeNumbers,
		CaseSensitive:       opts.CaseSensitive,
		MinNELen:            opts.MinNELen,
		CER:                 iox.RoundTo(ratePct(charTot), 4),
		NECER:               iox.RoundTo(ratePct(charNE), 4),
		UCER:                iox.RoundTo(ratePct(charU), 4),
		NERecall:            iox.RoundTo(neRecallPct, 4),
		NERecallSubstring:   iox.RoundTo(neSubstrPct, 4),
		NERecalledCount:     neRecalled,
		NETotalCount:        neTotal,
		NES:                 charNE.S,
		NED:                 charNE.D,
		NEI:                 charNE.I,
		NEN:                 charNE.N,
		NEC:                 charNE.C,
		US:                  charU.S,
		UD:                  charU.D,
		UI:                  charU.I,
		UN:                  charU.N,
		UC:                  charU.C,
		TotalS:              charTot.S,
		TotalD:              charTot.D,
		TotalI:              charTot.I,
		TotalN:              charTot.N,
		TotalC:              charTot.C,
		ByEntityType:        byTypeOut,
	}

	if opts.ComputeWER {
		w := iox.RoundTo(ratePct(wordTot), 4)
		nw := iox.RoundTo(ratePct(wordNE), 4)
		uw := iox.RoundTo(ratePct(wordU), 4)
		res.WER = &w
		res.NEWER = &nw
		res.UWER = &uw
		res.WordCounts = &WordCounts{NE: wordNE, U: wordU, Total: wordTot}
	}

	if opts.IncludeStrictNoTN && opts.NormalizeNumbers {
		strictOpts := opts
		strictOpts.NormalizeNumbers = false
		strictOpts.IncludeStrictNoTN = false
		strict, err := EvaluatePredictions(items, preds, strictOpts)
		if err != nil {
			return EvalResult{}, err
		}
		res.StrictNoTN = &StrictMetrics{
			CER:      strict.CER,
			NECER:    strict.NECER,
			UCER:     strict.UCER,
			WER:      strict.WER,
			NEWER:    strict.NEWER,
			UWER:     strict.UWER,
			NERecall: strict.NERecall,
			NES:      strict.NES,
			NED:      strict.NED,
			NEI:      strict.NEI,
			NEN:      strict.NEN,
			US:       strict.US,
			UD:       strict.UD,
			UI:       strict.UI,
			UN:       strict.UN,
		}
	}

	return res, nil
}

func normCharsForLag(text string, normalizeNumbers bool) []string {
	s := textnorm.PreprocessText(text, normalizeNumbers, false, true)
	out := make([]string, 0, len(s))
	for _, r := range s {
		if textnorm.IsIgnoredRune(r) {
			continue
		}
		out = append(out, string(r))
	}
	return out
}

func countSpuriousDictMentions(vocabSet map[string]struct{}, maxLen int, refNorm, hypNorm string) int {
	if len(vocabSet) == 0 || maxLen < 2 || hypNorm == "" {
		return 0
	}
	runes := []rune(hypNorm)
	n := len(runes)
	found := make(map[string]struct{})
	for i := 0; i < n; i++ {
		hi := i + maxLen
		if hi > n {
			hi = n
		}
		for j := i + 2; j <= hi; j++ {
			cand := string(runes[i:j])
			if _, ok := vocabSet[cand]; ok && !strings.Contains(refNorm, cand) {
				found[cand] = struct{}{}
			}
		}
	}
	return len(found)
}

// ComputeDelayMetrics scores commit lag (algorithmic & end-to-end), revision counts,
// final-flush ratio, and spurious dictionary NE mentions from commit_trace.jsonl + shared char timestamps.
func ComputeDelayMetrics(
	items []iox.DatasetItem,
	preds map[string]string,
	traces map[string]iox.CommitTrace,
	timestamps map[string]iox.CharTimestampEntry,
	neVocab []string,
	normalizeNumbers bool,
) *DelayMetrics {
	if len(traces) == 0 {
		return nil
	}

	vocabSet := make(map[string]struct{}, len(neVocab))
	maxNELen := 0
	for _, w := range neVocab {
		norm := strings.Join(normCharsForLag(w, false), "")
		rl := len([]rune(norm))
		if rl >= 2 {
			vocabSet[norm] = struct{}{}
			if rl > maxNELen {
				maxNELen = rl
			}
		}
	}

	var algoLagsMs, e2eLagsMs []float64
	tracedUtts := 0
	totalRevisions := 0
	totalFlushChars := 0
	totalCommittedChars := 0
	spuriousUtts := 0
	spuriousTotal := 0

	for _, it := range items {
		tr, hasTrace := traces[it.Key]
		if !hasTrace {
			continue
		}
		tracedUtts++
		totalRevisions += tr.RevisedTokens
		totalFlushChars += tr.FinalFlushChars
		totalCommittedChars += tr.TotalCommittedChars

		predTxt := tr.Prediction
		if p, ok := preds[it.Key]; ok && predTxt == "" {
			predTxt = p
		}
		refStr := strings.Join(normCharsForLag(it.Txt, false), "")
		hypStr := strings.Join(normCharsForLag(predTxt, normalizeNumbers), "")
		sp := countSpuriousDictMentions(vocabSet, maxNELen, refStr, hypStr)
		if sp > 0 {
			spuriousUtts++
			spuriousTotal += sp
		}

		ts, hasTS := timestamps[it.Key]
		if !hasTS || len(ts.CharEndS) == 0 {
			continue
		}
		refRunes := []rune(ts.RefNorm)
		if len(refRunes) != len(ts.CharEndS) {
			continue
		}
		refChars := make([]string, len(refRunes))
		for i, r := range refRunes {
			refChars[i] = string(r)
		}

		var hypChars []string
		var hypRecvS, hypWallS []float64
		for _, ev := range tr.Commits {
			chs := normCharsForLag(ev.Text, normalizeNumbers)
			for _, ch := range chs {
				hypChars = append(hypChars, ch)
				hypRecvS = append(hypRecvS, ev.ReceivedS)
				hypWallS = append(hypWallS, ev.WallCommitS)
			}
		}
		if len(hypChars) == 0 {
			continue
		}

		align := EditDistanceAlign(refChars, hypChars)
		ri, hi := 0, 0
		for col, op := range align.Ops {
			rTok := align.AlignedLab[col]
			hTok := align.AlignedRec[col]
			if op == opCor && ri < len(ts.CharEndS) && hi < len(hypRecvS) {
				algoLagsMs = append(algoLagsMs, (hypRecvS[hi]-ts.CharEndS[ri])*1000.0)
				e2eLagsMs = append(e2eLagsMs, (hypWallS[hi]-ts.CharEndS[ri])*1000.0)
			}
			if rTok != "" {
				ri++
			}
			if hTok != "" {
				hi++
			}
		}
	}

	if tracedUtts == 0 {
		return nil
	}
	flushPct := 0.0
	if totalCommittedChars > 0 {
		flushPct = float64(totalFlushChars) * 100.0 / float64(totalCommittedChars)
	}
	return &DelayMetrics{
		AlgoCommitLagMeanMs: iox.MeanPtr(algoLagsMs, 2),
		AlgoCommitLagP50Ms:  iox.PctPtr(algoLagsMs, 50, 2),
		AlgoCommitLagP95Ms:  iox.PctPtr(algoLagsMs, 95, 2),
		E2ECommitLagMeanMs:  iox.MeanPtr(e2eLagsMs, 2),
		E2ECommitLagP50Ms:   iox.PctPtr(e2eLagsMs, 50, 2),
		E2ECommitLagP95Ms:   iox.PctPtr(e2eLagsMs, 95, 2),
		AlignedChars:        len(algoLagsMs),
		TracedUtterances:    tracedUtts,
		MeanRevisions:       iox.RoundTo(float64(totalRevisions)/float64(tracedUtts), 4),
		UncommittedFlushPct: iox.RoundTo(flushPct, 2),
		SpuriousNEAudioPct:  iox.RoundTo(float64(spuriousUtts)*100.0/float64(tracedUtts), 2),
		SpuriousNEAvgCount:  iox.RoundTo(float64(spuriousTotal)/float64(tracedUtts), 4),
	}
}

func EvaluateASRFile(datasetJSON, asrFile, neVocabPath string, opts EvalOptions) (EvalResult, error) {
	items, err := iox.LoadDatasetJSONL(datasetJSON)
	if err != nil {
		return EvalResult{}, err
	}
	preds, err := iox.LoadASRFile(asrFile)
	if err != nil {
		return EvalResult{}, err
	}
	if neVocabPath != "" {
		if vocab, err := iox.LoadNEVocab(neVocabPath); err == nil {
			opts.NEVocab = vocab
		}
	}
	res, err := EvaluatePredictions(items, preds, opts)
	if err != nil {
		return EvalResult{}, err
	}
	if opts.CommitTracePath != "" {
		traces, err := iox.LoadCommitTraceJSONL(opts.CommitTracePath)
		if err != nil {
			return EvalResult{}, err
		}
		if len(traces) > 0 {
			timestamps, err := iox.LoadCharTimestamps(opts.TimestampsPath)
			if err != nil {
				return EvalResult{}, err
			}
			res.Delay = ComputeDelayMetrics(items, preds, traces, timestamps, opts.NEVocab, opts.NormalizeNumbers)
		}
	}
	res.Dataset = datasetJSON
	res.ASRFile = asrFile
	return res, nil
}

# Aletheia: Evidence-Grounded Suspicious Activity Report Generation from Transaction Graphs

> **Draft status (14 December 2026).** Working draft for *Expert Systems with Applications*.
> Every measured number carries a bracketed pointer to the repository record it comes from
> (`RESULTS.md`, `CLAUDE.md`, `PHASE_LOG.md`, `DECISIONS.md` or a metrics file under
> `artifacts/`). **Section 4.2 contains working estimates for blocked experiments, not
> experimental results or confidence intervals.** Section 4.3 records which exhibits belong in the final paper;
> Section 5.1 separates proposed work from the existing protocol. Formal citation work is
> deferred.

## Abstract

Anti-money-laundering systems increasingly use transaction graphs to identify suspicious activity, but a detection score is not an investigator-ready explanation. Aletheia addresses the subsequent drafting task: generating a Suspicious Activity Report (SAR) narrative from a flagged transaction subgraph while making its evidential limitations explicit. Its primary contributions are a paired graph–narrative corpus and a bidirectional fact layer that supports corpus construction and faithfulness evaluation. Deterministic Bronze narratives are available; verified Silver rewrites and human-authored Gold narratives remain pending. The measurement framework distinguishes supported, contradicted and unverifiable assertions, reports a per-narrative Zero-Hallucination Rate, and separately measures omission of exculpatory context. A GATv2 encoder, projection layer and QLoRA-adapted Llama-3.1-8B serve as the system under test, not as a novel fusion architecture. In the full-data pilot and in a reduced-data regime run at three seeds, the graph-conditioned system was indistinguishable from a shuffled-graph control on the prespecified probe, with the control numerically ahead at every reduced-data seed, although small differences occurred in individual test metrics. [RESULTS.md §§4.9, 4.11.1] The template corpus also exhibits substantial exculpatory omission despite its construction from recorded facts. [RESULTS.md §4.2] Additional runs, human validation and real-substrate evaluation remain incomplete. Section 4 separates measured results from estimates and identifies unavailable results rather than treating them as zero.

## 1. Introduction

Financial institutions must investigate patterns that may be dispersed across many transactions and counterparties. Graph-based anti-money-laundering (AML) models offer a way to represent these relationships, but their immediate output is often a classification or risk score rather than an account of the evidence. A statement such as “node is illicit, score 0.87” is not an explanation of what occurred: it does not identify the transaction relationships, their timing, or the observations that qualify the suspicion. It also risks presenting a model prediction as a finding of wrongdoing. An investigator preparing a Suspicious Activity Report (SAR) instead needs an intelligible, reviewable account of the relevant activity, with uncertainty and countervailing evidence preserved. The task considered here is to assist that work by drafting a narrative from a flagged transaction subgraph, not to determine guilt or file a report without human review.

The distinction between detection and explanation matters for both modelling and evaluation. Graph detectors learn from relational structure, while a useful narrative must say what can actually be supported by the case. A model might assign a high risk score for a legitimate statistical reason yet generate an incorrect amount, attribute a business identity absent from the data, or turn an association into an allegation of criminality. Conversely, it might produce a superficially plausible description while omitting evidence that weakens the suspicion. Textual fluency is therefore insufficient: the generated draft must remain traceable to available evidence, and its omissions must be examined alongside the claims it makes.

A major obstacle is the absence of a public paired corpus of transaction graphs and SAR narratives identified in the reviewed literature. Actual SARs are confidential by statute, restricting the availability of case-level narratives for open model development. [CITATION NEEDED] Public graph datasets typically support detection rather than narrative supervision. AMLworld supplies synthetic transaction data with laundering-pattern labels (Altman et al., 2023), while Elliptic2 offers an access-gated real Bitcoin subgraph benchmark with different and more limited observable facts (Bellei et al., 2024). Neither supplies the public graph–SAR narrative pairs needed for the present task. The corpus gap is thus not remedied simply by using a stronger graph classifier.

We address this problem through a tiered corpus design. Bronze narratives are rendered deterministically from structured case facts and provide an auditable, stylistically constrained starting point. Silver is designed as a set of language-model rewrites of Bronze, each subject to automated verification and bounded repair before acceptance; Silver generation remains pending. Gold is reserved for human-authored narratives produced without exposure to generated text; the annotation machinery and sample are prepared, but human narratives remain pending. The tiers share a common record and validation framework, rather than treating generated prose as its own source of truth. The available corpus should consequently be understood as the Bronze component of a broader construction programme, not as completed Silver or Gold data.

The central requirement is faithfulness to the evidence available for a particular case. We adopt the operational position that a single fabricated fact can make a SAR draft unfileable without correction; a high average proportion of supported assertions does not make the remaining fabrication safe. The fact layer extracts a structured record from a case and checks claims against it in the reverse direction. It preserves a distinction between a supported claim, a contradiction and a claim that the available record cannot verify. Its extractor is calibrated against an independent oracle: a round trip alone can confirm that two components agree while leaving a shared error undetected. The framework also reports Zero-Hallucination Rate (ZHR), an all-or-nothing per-narrative measure based on detected contradictions, alongside unverifiable claims and a separate measure of exculpatory omission. ZHR is not proof that every statement is true, because the claim extractor and the underlying data have limits.

Aletheia uses a graph attention encoder, a projector into a language model's embedding space, and a QLoRA-adapted Llama-3.1-8B generator as a system under test. This family of graph-to-language-model interfaces is established, not an architectural novelty (Perozzi et al., 2024; Chen et al., 2024; He et al., 2024). Its value here is that it permits a substantive question: does conditioning on the correct graph improve a narrative when the same case facts are also available as text? In the seed-42 pilot, the full system and a control receiving deranged graph tokens were indistinguishable under the prespecified probe criterion. [RESULTS.md §4.9] This negative finding is part of the result, not a reason to reinterpret the control away; it does not imply that every metric was exactly equal or establish a universal absence of graph effects.

The contributions are as follows:

1. **A paired-corpus construction and release framework:** a deterministic Bronze graph–narrative corpus, with specified verification and annotation procedures for the still-pending Silver and Gold tiers.
2. **A bidirectional measurement instrument:** a frozen structured fact record used both to construct narratives and to check claims, with extraction calibrated against an independent oracle and substrate-specific unavailable facts represented explicitly.
3. **A safety-oriented evaluation framework:** per-narrative ZHR, a taxonomy of assertion errors and a separately reported measure of H9, the omission of material exculpatory facts. These complement rather than replace assessment of coverage and unverifiable content.
4. **A controlled test of graph conditioning:** an established graph-to-soft-token architecture evaluated against shuffled-graph and other controls, retaining negative and incomplete results rather than treating the architecture as a contribution by assumption.

The remainder of the paper is organised as follows. Section 2 reviews the relevant detection, graph-to-text, faithfulness and SAR-drafting literature. Section 3 presents the methodology. Section 4 separates measured results, planning estimates and selected exhibits. Section 5 discusses limitations and prioritises future work; Section 6 concludes.

## 2. Literature Review

### 2.1 Graph-based anti-money-laundering detection

Financial transactions naturally form directed, attributed graphs: accounts or other units participate in transactions, and relationships may carry amounts, times and institutional context. Graph learning can use both local features and relations among transactions to identify patterns that are difficult to describe through isolated records. The benchmark landscape nevertheless contains distinct prediction units and labelling regimes. A score for an edge-level detector cannot automatically be compared with a score for classifying an extracted case, still less with a measure of the truthfulness of a generated narrative.

AMLworld provides realistic synthetic financial transactions with labelled laundering patterns and is a useful development substrate when ground truth and transaction attributes are required (Altman et al., 2023). Its synthetic nature enables more complete access to generating labels than is ordinarily available for real financial activity, but it also limits claims about performance on real institutions. Studies of directed multigraphs show the importance of how models represent direction, multiple edges and edge-associated information (Egressy et al., 2024). Those detection results motivate strong graph encoders and appropriate ablations; they do not themselves establish that a detector can produce a faithful explanatory report.

The Elliptic line of work motivates evaluation on real cryptocurrency activity. Elliptic2 focuses on subgraph representation learning over anonymised Bitcoin clusters, with labels attached to subgraphs rather than individual accounts (Bellei et al., 2024). This distinction has linguistic consequences: a labelled subgraph does not license the assertion that every node is individually illicit. Nor do anonymised features license invented real-world entity types. Aletheia's Elliptic2 pathway is designed to withhold facts that the substrate does not supply, but access has not been obtained and no Elliptic2 evaluation is reported here. [CLAUDE.md §9] The original Elliptic benchmark is also used in work on graph-based compliance explanations, although it is not interchangeable with Elliptic2's subgraph task (*Regulatory Graphs and GenAI*, 2025).

Benchmark comparisons require care about prevalence and metric. The Elliptic2 results discussed by Bellei et al. include micro-averaged classification measures and precision–recall measures, which respond differently to class imbalance. Likewise, a transaction-level minority-class F1 on AMLworld is not directly comparable to case-level area under the precision–recall curve (AUC-PR), even if both use the same underlying synthetic dataset (Altman et al., 2023; Egressy et al., 2024). For narrative generation, the unit changes again: a convincing detector score says nothing by itself about whether a particular sentence is supported, whether it omits mitigating context, or whether the information needed to substantiate it was present at all.

*Exploring the In-Context Learning Capabilities of LLMs for Money Laundering Detection in Financial Graphs* serialises local financial subgraphs and uses few-shot prompting to assess suspicion and generate justifications. The study motivates separating zero-shot and few-shot baselines and breaking results down by typology. A justification accompanying a detection decision, however, is not a case-complete SAR draft, and detection precision and recall do not validate its assertions. Aletheia's facts-only arm likewise uses a textual representation, but tests whether graph tokens improve generation rather than reproducing that detection task.

### 2.2 Graph-to-text generation and graph-conditioned LLMs

Aletheia draws on an established body of work connecting structured graphs to language models. GraphToken compresses graph information into a fixed number of learned input embeddings. LLaGA projects structure-aware graph sequences into the language model's embedding space; GraphGPT uses a text-grounded graph encoder and graph instruction tuning. G-Retriever retrieves a relevant subgraph and supplies it through both a graph soft prompt and a textual representation. These systems demonstrate ways to supply graph information, not that a generator will rely on it when the text already supplies the needed evidence.

These systems differ in their graphs, training objectives and interfaces, but their common principle is directly relevant: a learned representation of a graph can be presented to a language model through a projection or soft prompt. Aletheia's GATv2–projector–language-model pathway belongs to this family. Neither the presence of a projector nor the use of graph-derived soft tokens is claimed as a new architecture. The domain adaptation to account-level SAR narratives, the available fact record, and the controlled evaluation of whether graph information is used are the aspects investigated here.

Representation-level conditioning and textual serialisation have different affordances. Soft tokens may compress structural information and allow the model to consume a learned graph representation without spelling out every edge. A serialised fact record, by contrast, makes particular observed values directly available in text and can be checked field by field. Compression does not guarantee that exact identifiers, amounts or temporal facts are recoverable, while serialisation may dominate the model's behaviour when both pathways are present. Thus a model that produces a plausible narrative after receiving graph tokens has not demonstrated that it used the correct graph. A derangement control, in which graph tokens are associated with different cases, tests this dependence more directly; a facts-only control tests whether the graph pathway is needed at all.

G-Retriever reports both graph-element validity (nodes and edges) and an all-or-nothing fully-valid-graph rate on SceneGraphs. Its separate WebQSP ablation removes the graph encoder, projection layer, textualised graph and retrieval in turn, reporting answer accuracy as Hit@1 rather than graph validity. This motivates reporting both claim- and narrative-level scores and isolating input channels. A reference to an existing node or edge does not establish that a sentence about it is correct, and fully valid graphs are not directly comparable with SAR ZHR.

Two later evaluations sharpen the distinction between **information encoded**, **information used** and **task performance**. CLEGR compares graph-language models with unimodal controls on tasks designed to require both textual semantics and topology; its results show why a strong score on an ordinary benchmark is not evidence of joint reasoning. *On the Token Collapse Phenomenon in Textual Graph Soft Prompting* uses fixed-weight token swaps, mean-token replacements and a graph-independent prompt with the same projector. In its default graph question-answering setup, competitive scores persisted without a resolved benefit from case-specific graph-token variation. This is a precedent for Aletheia's controls, not proof that its tokens collapse. A1 tests mismatched graph training, B7 tests removal of the graph pathway, and a fixed-checkpoint swap tests inference-time dependence. Attention and gate values are supporting diagnostics, not causal evidence by themselves.

### 2.3 Faithfulness and hallucination evaluation in data-to-text and LLM generation

ToTTo uses highlighted source cells to control what a description should cover and annotators to revise candidate text against the source. Its baselines still produce fluent but unsupported phrases. PARENT aligns generated and reference text with source records before scoring precision and recall; its evaluation shows why reference-only overlap can mislead when the reference and record diverge. For Aletheia, the lesson is to separate source-checked correctness, coverage of required evidence and resemblance to a human draft. Gold overlap can inform analysis of wording but cannot substitute for checking the case facts or directly measure readability.

FActScore decomposes long-form text into atomic facts and measures the fraction supported by a knowledge source, using human judgements to evaluate the automatic scorer. This complements a report-level binary: the claim fraction shows how much information is supported; the binary shows how often at least one detected contradiction occurs. Neither denominator measures omissions. The SAR setting also requires preserving the distinction between a contradicted claim and a claim that cannot be checked because the case record lacks the relevant evidence.

Aletheia makes the narrative, rather than the individual claim alone, an important unit of assessment. ZHR records the proportion of narratives without detected contradictory claims; it is reported with the number of narratives containing no extracted claims, because an empty extraction must not be mistaken for a faithful report. The measure is bounded by claim-extraction sensitivity and by what the underlying fact record can establish. In particular, absence of a detected contradiction is not equivalent to universal support: unverifiable claims are reported separately, as are coverage and critical errors. A narrative may also be technically accurate in what it asserts while failing to present a salient countervailing fact.

This motivates H9, omission of exculpatory context, as distinct from assertion-level hallucination. Its interpretation depends on a salience definition and on whether a fact is materially relevant, so automated detection is not a substitute for human adjudication. The Bronze result illustrates the difference between these axes: a deterministic narrative derived from recorded values can exhibit high assertion faithfulness and still omit material context. [RESULTS.md §§4.1–4.2] Independent calibration is equally important. If a renderer and checker agree because both rely on the same mistaken extraction, their agreement does not validate the extracted facts; an independent oracle addresses this failure mode without eliminating the need to assess claim-extractor sensitivity.

### 2.4 Explainability for financial-crime models and automated SAR drafting

Explainability in financial crime ranges from feature or network attribution to natural-language accounts of suspicious activity. These outputs serve different purposes. An attribution describes how model inputs relate to a prediction; a SAR draft must describe case evidence accurately, distinguish observed facts from inference, and avoid turning suspicion into proof. Such a draft remains an investigator aid rather than an autonomous regulatory filing. The need for an evidential record is especially acute when the underlying data are incomplete or when a case captures only part of a wider transaction pattern.

The original SCAFDS preprint is a close precedent for SAR drafting from graph-model outputs. It describes thresholded attribution-based generation on institution-level interbank graphs and assesses assertion traceability to numerical pipeline outputs. Traceability is not a verdict that the assertion is true, and institution-level attribution is not the same evidence as an account-level transaction record. The revised preprint, *Auditing fraud-specific edge features in graph attention models for interbank fraud surveillance*, reverses the original edge-feature gain conclusion after correcting a message-passing defect and adding label-independent edge controls, a simple exposure baseline and paired comparisons over seeds. Use the original version to describe the drafting precedent, not to support an edge-feature benefit. The revision also motivates auditing time-dependent label semantics and ruling out simpler explanations for encoder gains before attributing them to graph structure.

Other work illustrates the breadth of the emerging field. *Co-Investigator AI* (2025) explores agentic SAR drafting and expert assessment, while *Regulatory Graphs and GenAI* (2025) considers GNN- and language-model-based compliance explanations. As described in the reviewed sources, neither reports a quantified hallucination rate for its narratives. This does not show that such systems are unfaithful; it identifies a difference between demonstrating an approach to drafting and measuring specific evidential failure modes. Prior patent documents also describe automatic SAR generation from tabular data and generative-AI-based validation against structured SAR data (Actimize, US12469007B2; Actimize, US12536544B2). These are relevant prior art, not evidence that the particular graph–fact evaluation presented here is architecturally unprecedented.

### 2.5 Gap statement

The literature reviewed here establishes useful components: financial-graph detection, learned graph-to-language interfaces, graph validity evaluation, attribution-grounded SAR generation and automated narrative validation. It does not, in the sources identified by our search, supply a public paired transaction-graph and SAR-narrative corpus with the tiered construction and common checking framework proposed here. Nor did we identify a study combining a two-way fact layer with independent-oracle calibration, per-narrative ZHR, explicit H9 exculpatory-omission measurement, and a deranged graph-token control for SAR generation. This is a bounded statement about the reviewed literature, not proof that no unpublished or unsearched work exists.

The gap is not that previous authors neglected to use a graph projector, to assess any all-or-nothing output validity, or to ground SAR text in detector outputs: those precedents exist. It is the joint problem of constructing available evidence–narrative pairs, measuring both assertion errors and missing counterevidence against an independently calibrated instrument, and testing whether the correct graph adds value beyond textual facts. Aletheia addresses that problem with a partly realised corpus and an experimental framework whose negative and pending results are integral to the interpretation.

| Research strand | Evaluation practice worth retaining | Boundary for Aletheia |
|---|---|---|
| AMLworld directed multigraphs; Elliptic2; revised interbank audit | Minority-class and precision–recall metrics, edge-feature controls, prevalence, paired effects | Compare detectors only within a matched task, split and label unit; do not rank published transaction-, institution- and subgraph-level scores against ours. |
| G-Retriever; CLEGR; graph-token collapse audit | Component removals, unimodal and graph-independent controls, fixed-weight swaps, separate measures of component validity and task success | Report what each control isolates; GraphQA accuracy, validity and token geometry do not establish SAR faithfulness. |
| ToTTo; PARENT; FActScore | Source-grounded precision and coverage, atomic verification, manual error analysis and human validation | Keep source correctness, omissions and Gold similarity separate; do not import benchmark scores or adopt an unvalidated scorer as the headline. |
| SCAFDS v1; Co-Investigator AI; regulatory graph explanations | Assertion traceability, expert assessment of completeness and usefulness, example-level audits | Keep detector attribution distinct from case evidence; validate H9 materiality and investigator outcomes directly. |

## 3. Methodology

### 3.1 Problem formulation

Aletheia takes as input a flagged financial-transaction case represented by a focal entity and its associated transaction subgraph. Its output is a draft Suspicious Activity Report (SAR) narrative describing evidence within that case for an investigator to review. The system does not determine guilt or replace the upstream decision to investigate. A case is a bounded view of activity, not necessarily the complete laundering scheme; consequently, its narrative must not present the observed fragment as a complete account of events.

The methodological constraint is that narrative claims should be supported by the case evidence and should not assert attributes that the substrate cannot supply. This is an objective rather than a guarantee: a generative model can violate it, and the automatic verifier can miss or misclassify claims. Adequacy is a separate requirement: an account that contains no detected falsehood can still omit information essential to a balanced assessment. The paired corpus and the fact-based evaluation instrument operationalise these requirements; the graph-conditioned language model is the system tested with them.

### 3.2 Data substrates and case construction

The primary development substrate is IBM AMLworld HI-Small, a synthetic transaction network with transaction attributes and labelled laundering streams (Altman et al., 2023). The ingested graph contains 515,088 nodes and 5,078,345 directed transaction edges and covers eight laundering typologies: fan-in, fan-out, gather-scatter, scatter-gather, cycle, random, bipartite and stack [CLAUDE.md §9]. Cases are extracted as two-hop neighbourhoods around focal accounts within a window capped at 48 hours; a case can therefore contain only part of a labelled stream [PHASE_LOG.md Phase 2]. Stream membership is not evidence that the complete typology appears inside every extracted case.

Case identifiers are assigned to frozen, temporally disjoint train, validation and test manifests. The leakage auditor is independent of the split construction and checks, among other risks, temporal separation and label leakage [PHASE_LOG.md Phase 2]. The counts below refer to the manifest, before corpus eligibility filtering:

| Split | Cases | Source |
|---|---:|---|
| Train | 10,932 | [PHASE_LOG.md Phase 2] |
| Validation | 2,028 | [PHASE_LOG.md Phase 2] |
| Test | 3,196 | [PHASE_LOG.md Phase 2] |

Elliptic2 is the intended real-world demonstration substrate, not a completed external validation. It consists of anonymised Bitcoin clusters and labelled subgraphs (Bellei et al., 2024). Its access has not been requested, and no Elliptic2-derived result is reported [RESULTS.md §5]. An explicit substrate availability mask prevents the narrative and verifier from treating unavailable fields as known. In particular, Elliptic2 does not license claims about monetary amounts, actual currencies, wall-clock timestamps, institutional identities or entity types; its labels apply to subgraphs rather than individual nodes. Anonymised feature values must not be given invented financial interpretations. This constraint is essential to comparing substrates with fundamentally different evidence, rather than filling missing information with plausible prose.

### 3.3 Fact extraction and verification

Each case is mapped to a structured `case_facts` record under the frozen schema version 1.0.0 [CLAUDE.md §5]. The record makes case-level evidence addressable by field, including entity inventory, structural motifs, flow, timing, labels and substrate availability. The same fact layer supports corpus construction and reverse-direction verification: claims extracted from generated text are checked against the corresponding record and assigned **SUPPORTED**, **CONTRADICTED** or **UNVERIFIABLE**. Supported means consistent with the record under the declared claim-specific tolerance; contradicted means that a checkable claim conflicts with it; unverifiable means that the record cannot adjudicate it. Unverifiable claims are retained as a distinct diagnostic category, not converted into support or contradiction.

Unavailable evidence is represented by a typed `Unavailable` sentinel with a reason. It differs from a measured null, which indicates that an applicable measurement found no value, such as no detected cycle. A checker must preserve this distinction: absence of a measurable phenomenon is not absence of the capability to measure it. Likewise, monetary flows in different currencies are not summed without exchange rates. Mixed-currency aggregates are withheld where required and per-currency breakdowns are retained (D-033).

This layer is treated as a measurement instrument, not merely a data transformation. A round-trip test alone can be circular: if an extractor writes an incorrect value and a probe states that same value, the checker can still confirm it. Calibration therefore also uses an independently implemented oracle that derives expected facts without importing the project's fact layer (D-034). This reduces shared implementation error but does not eliminate limitations in claim extraction or human interpretation.

### 3.4 Construction of the paired corpus

The corpus distinguishes deterministic, machine-rewritten and human-authored tiers rather than describing synthetic text as real SARs. All tiers use a shared training-record contract and are subject to validation against the same case evidence. The tiers have different present statuses.

**Bronze** is rendered deterministically from case facts using templates and reversible value formatters. It contains 15,707 narratives: 10,488 train, 2,027 validation and 3,192 test records [RESULTS.md §4.11]. Its counts differ from the split-manifest counts because corpus eligibility and duplicate checks remove some cases. In the Phase 10 evaluation, all 296,196 extracted claims were supported, with no narrative lacking extracted claims [RESULTS.md §4.1]. This is a regression check on a constructed reference and its verifier, not evidence that a learned generator is perfectly faithful. It also says nothing about omissions of relevant evidence.

**Silver** is designed as a set of teacher rewrites of Bronze, with deterministic, balanced assignment to teachers from different model families. Candidate rewrites undergo claim extraction and verification; a failed candidate receives at most two targeted repair attempts before discard (D-046). The discard log is a research deliverable because it exposes the selection imposed by the verifier. Silver has not been built as a usable full corpus. A subsequent substitute-teacher pilot did run, however: it covered 300 cases and discarded 94% under the frozen gates, with the causes of salience drops not yet fully audited [RESULTS.md §4.12]. The pilot must not be represented as either a completed Silver corpus or an absence of teacher calls.

**Gold** is intended to consist of independently human-authored narratives using the documented annotation protocol, without showing annotators generated narratives. The held-out sample has been reserved, but no Gold narrative has yet been written [CLAUDE.md §9]. Gold items are excluded from generator training; their intended role is independent reference and human assessment, not augmentation of the training targets.

### 3.5 Graph-conditioned generator

The principal encoder is an edge-feature-aware GATv2 model operating on case-local graph features. Five comparison architectures isolate the encoder choice: GINE, GraphSAGE, GCN, a graph transformer with a virtual node, and a multilayer perceptron (MLP) control without message passing [CLAUDE.md §9]. The MLP control tests how far node-local summaries can go without graph propagation. Features are recomputed from the case's own edges, rather than borrowing global graph aggregates that could encode activity across temporal boundaries.

For the full generator, pooled graph representations are projected into the language model's embedding space and supplied as soft prefix tokens alongside serialised case facts. This graph-to-language-model pattern is established prior work rather than a claimed architectural invention (Perozzi et al., 2024; He et al., 2024). The fusion projector remains in full-precision floating point during training, rather than being quantised with the language model (D-069). The decoder is Llama-3.1-8B adapted using QLoRA. Training loss is computed on the target completion only: prompt tokens, graph-prefix tokens and padding do not contribute. Distinct learning rates are assigned to LoRA parameters, the fusion projector and an encoder when it is unfrozen, respectively $2\times10^{-4}$, $10^{-3}$ and $10^{-5}$ [DECISIONS.md D-070].

The original full-data Gate 8 pilot trained for one epoch on Bronze only, with per-device batch size one and gradient accumulation of 32 [DECISIONS.md D-104–D-105; RESULTS.md §4.9]. Later demo-sprint checkpoints were retrained from scratch on 1,573 Bronze cases, selected deterministically by case identifier from the frozen train split; they used one Bronze epoch, batch size one with accumulation 32, and an ungated pre-quantised mirror of the same Llama-3.1-8B Instruct weights [DECISIONS.md D-120; RESULTS.md §4.11]. The sprint omitted the overfit check and used a 100-case, identifier-ordered test slice [DECISIONS.md D-120]. Sprint and original full-split results thus represent different training and evaluation regimes and must not be treated as interchangeable.

### 3.6 Experimental design and controls

The declared matrix separates template, classifier-assisted, text-conditioned and graph-conditioned systems. B1 renders the deterministic Bronze template; B2 combines the GATv2 classifier with template generation. S1 is the full graph-plus-serialised-facts system. B7 fine-tunes the same language-model family on serialised facts without graph tokens, testing whether the graph pathway adds information beyond the text representation. S2 removes serialised facts and tests whether graph tokens alone carry usable case information. These are contrasts in information access, not merely alternative model names.

A1 is the central graph-mismatch control: it uses S1's design but supplies graph representations from other cases. Its permutation is a derangement, with no fixed points, rather than an unconstrained random permutation that could leave some graphs matched to their own narratives (D-071). Singleton batches use a ring-buffer mechanism for foreign graphs. This control tests dependence on the correct case graph, while B7 tests the consequence of removing the graph pathway entirely.

Raw model outputs and guard-assisted outputs answer different questions. All main trained-system rows are decoded without the guard; A5 applies the guard to S1 and is reported separately, so verifier selection is not mistaken for intrinsic model faithfulness (D-073, D-116). The registered seed policy assigns three seeds to S1, S2, A1 and B7, and one seed to the other systems; a single-seed row does not imply a variance estimate [DECISIONS.md D-081]. The registered multi-seed design should not be confused with results already completed.

Gate 8 asks whether the correct graph affects a faithful narrative, rather than inferring graph use merely from the presence of a projector. Its diagnostic comparison examines the S1–A1 probe supported-rate gap at aligned training steps, using a 0.02 indistinguishability tolerance; it is interpreted together with the fusion gate value, attention to soft tokens relative to uniform attention, and a foreign-graph output test [RESULTS.md §4.9; DECISIONS.md D-114]. The original seed-42 pilot was indistinguishable under that rule; this is a single-seed pilot, not completion of the registered three-seed comparison [RESULTS.md §4.9].

### 3.7 Evaluation metrics and measurement limits

Faithfulness leads the evaluation. For $N$ narratives, let $C_i$ be the set of claims extracted from narrative $i$, and let $v(c)$ be the checker's verdict. The headline Zero-Hallucination Rate (ZHR) is the per-narrative proportion with no extracted contradicted claim:

$$\operatorname{ZHR}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\!\left[\nexists c\in C_i:\ v(c)=\mathrm{CONTRADICTED}\right].$$

ZHR is not the fraction with all claims supported: unverifiable claims do not themselves fail this binary. In addition, a narrative with no extracted claims receives a perfect ZHR under the implementation, making the count of such narratives an essential companion diagnostic (D-077). Claim precision, contradiction rate and unverifiable rate are reported alongside the headline; macro-averaged narrative scores and pooled claim-level quantities must not be conflated.

Coverage measures a different question: whether the narrative mentions the facts required by a typology-specific salience list frozen before generation. If $R_i$ is the set of required, applicable fields and $M_i$ those mentioned, case-level coverage is

$$\operatorname{Coverage}_i=\frac{|M_i\cap R_i|}{|R_i|}.$$

Fields unavailable on the substrate or carrying a measured null are excused from $R_i$; an empty required set is not awarded perfect coverage. Coverage does not by itself establish that a mentioned fact is correct. Salience lists share core case descriptors and add typology-dependent requirements, such as the relevant fan width or both sides of a gather-scatter pattern.

The frozen taxonomy distinguishes H1 entity fabrication, H2 numeric error, H3 temporal error, H4 attribution fabrication, H5 typology error, H6 regulatory fabrication, H7 guilt overclaim, H8 unsupported inference and H9 omission of exculpatory evidence. The Critical Error Rate is the proportion of narratives with at least one H4, H6 or H7 finding, reported separately rather than diluted into an average over claims (D-077). H9 differs from the other classes because it concerns evidence left out, not a claim explicitly made. It is assessed against salient exculpatory facts and requires particular attention to materiality and annotation agreement.

Method A extracts claims using deterministic slot alignment and surface cues before applying the checker. Cue attribution can make an otherwise unaligned quantity checkable, but cannot soften a contradiction; a quantity with no applicable cue remains unverifiable (D-076). Sensitivity is consequently dependent on the cue inventory. Method B independently decomposes text and judges claims against serialised facts without calling the shared checker; planned agreement measures include claim-verdict, claim-boundary and narrative-decision kappa (D-078). The registered frontier-judge agreement remains unmeasured. A substitute-judge kappa has been reported, but segmentation mismatch and judge errors prevent treating it as validation [RESULTS.md §5].

A further limitation is that Method A misses certain negated errors. The supplementary negation sweep checks two specifically defined negated-typology and negated-flag cases against available facts and reports a second ZHR column alongside the original, without altering the frozen instrument (D-123). It is a lower-bound sensitivity analysis, not an exhaustive correction for all missed claims [RESULTS.md §4.12.1]. Lexical and semantic overlap metrics are secondary to faithfulness and await human-authored Gold references [RESULTS.md §5].

### 3.8 Planned human evaluation

The planned decision-setting study uses blinded system identities and a balanced incomplete block design so raters need not assess every system on every case. A shared anchor block supplies overlapping ratings for ordinal Krippendorff alpha; without shared units, inter-rater agreement would not be estimable (D-088). Friedman analysis is planned on rater-blocked means and Durbin analysis on case blocks, reflecting the incomplete design rather than assuming complete blocks (D-089). The study would assess decision-relevant outcomes and the relationship between human judgement and automated metrics. It has not been run: ethics approval has not yet been applied for and no rater has been recruited [CLAUDE.md §9]. Its outputs must not be presented as measured validation.

### 3.9 Reproducibility

Reproduction depends on the frozen fact schema and versioned vocabulary, committed case-ID split manifests with content hashes, and recorded provenance rather than runtime reconstruction of splits. Each run records its Git revision, resolved configuration, data-manifest hash, seeds and library versions in a run context [CLAUDE.md §5]. Results are written to distinct run directories, preserving negative and null findings. The released quickstart runs the actual evaluation on a committed stratified Bronze fixture and compares its output exactly against a committed golden file; its fixture-weighted scores are not full-corpus estimates [CLAUDE.md §9]. These measures support auditability, but cannot substitute for the missing external substrate, Gold references, completed multi-seed comparisons or human study.

## 4. Results

> **Reading guide.** Section 4.1 contains recorded measurements. Section 4.2 contains
> forecasts only; its charts are editorial planning aids, not results figures. Section 4.3
> specifies the evidence to carry into the final paper.

### 4.1 Measured so far

**Corpus faithfulness.** Bronze is deterministic and renders from the fact record; its perfect measured Zero-Hallucination Rate (ZHR) is therefore a regression property of the corpus and instrument, not evidence of learned generation quality. ZHR and H9 answer different questions: the former concerns detected contradicted assertions, whereas the latter concerns omitted exculpatory information.

| Bronze corpus measure | Measured value | Source |
|---|---:|---|
| Narratives | 15,707 | [RESULTS.md §4.1] |
| ZHR | 1.0000 | [RESULTS.md §4.1] |
| Claims scored / supported | 296,196 / 296,196 | [RESULTS.md §4.1] |
| Contradicted / unverifiable claims | 0 / 0 | [RESULTS.md §4.1] |
| Narratives with no extracted claims | 0 | [RESULTS.md §4.1] |
| Fact coverage, mean [95% CI] | 0.8595 [0.8592, 0.8598] | [RESULTS.md §4.1] |
| H9, per-narrative exculpatory omission | 0.9179 | [RESULTS.md §4.2] |

The independent Phase 4 harness counted 296,195 claims rather than 296,196; these counts arise from different extractors and should not be conflated. [RESULTS.md §4.1]

**Bronze coverage by case category.** The required fact sets differ by typology, so this
is not a typology classifier ranking. Retrieve the category denominators before using
this breakdown as a final exhibit. [RESULTS.md §4.3]

| Case category | Fact coverage |
|---|---:|
| Unclassified | 0.862 |
| Random | 0.848 |
| Fan-in | 0.843 |
| Fan-out | 0.841 |
| Gather-scatter | 0.834 |
| Scatter-gather | 0.824 |
| Stack | 0.824 |
| Cycle | 0.784 |
| Bipartite | 0.770 |

**Encoder performance.** The following are test AUC-PR means and reported standard deviations across seeds; the ablation effects are those reported by the original encoder analysis.

| Encoder arm or ablation | Test AUC-PR or effect | Interpretation | Source |
|---|---:|---|---|
| Graph transformer | 0.8877 ± 0.0190 | Above GATv2, not significant in the original analysis | [RESULTS.md §4.5] |
| GIN | 0.8801 ± 0.0056 | Above GATv2, not significant | [RESULTS.md §4.5] |
| GATv2 | 0.8720 ± 0.0136 | Primary encoder | [RESULTS.md §4.5] |
| MLP control, without message passing | 0.8017 ± 0.0407 | Strong node-local control | [RESULTS.md §4.5] |
| GraphSAGE | 0.7861 ± 0.0101 | Message-passing comparison | [RESULTS.md §4.5] |
| GCN | 0.7137 ± 0.0213 | Message-passing comparison | [RESULTS.md §4.5] |
| GATv2 minus MLP | +0.070 | Excludes zero at each seed | [RESULTS.md §4.5] |
| Edge-feature contribution | +0.114 | Significant | [RESULTS.md §4.6] |
| Positional-encoding contribution | +0.002 | Not significant | [RESULTS.md §4.6] |
| Focal loss minus weighted BCE | −0.006 | Not significant | [RESULTS.md §4.6] |

A separate machine replication found the graph transformer significantly ahead of GATv2, contrary to the original analysis; the original comparison should therefore not be presented as a robust ranking across environments. [RESULTS.md §4.9]

**Full test split and Gate 8.** The trained seed-42 arms used Bronze-only training for one epoch and greedy, unguarded decoding. B1 and B2 are deterministic. All rows below cover the same 3,192 test cases. [RESULTS.md §4.9]

| System | ZHR | Fact coverage | H9 | Source |
|---|---:|---:|---:|---|
| B1: template | 1.000 | 0.853 | 0.903 | [RESULTS.md §4.9] |
| B2: classifier and template | 1.000 | 0.853 | 0.903 | [RESULTS.md §4.9] |
| S1: graph and serialised facts, seed 42 | 0.979 | 0.766 | 0.903 | [RESULTS.md §4.9] |
| A1: shuffled-graph control, seed 42 | 0.9715 | 0.778 | 0.903 | [RESULTS.md §4.9] |

The H9 findings occur on the same cases across these systems, consistent with reproducing the template's omissions. B2's added classifier sentence also produces unverifiable claims, so its ZHR should not be read as perfect claim precision. [RESULTS.md §4.9]

| Seed-42 Gate 8 diagnostic | Measured value | Source |
|---|---:|---|
| S1 / A1 probe supported rate | 0.99487 / 0.99490 | [RESULTS.md §4.9] |
| Fusion gate, initial to final | 0.620 to 0.619 | [RESULTS.md §4.9] |
| Soft-token attention / uniform reference | 0.0006–0.0010 / 0.017–0.019 | [RESULTS.md §4.9] |
| Attention lift relative to uniform | 0.03–0.055 | [RESULTS.md §4.9] |

**Full regime, multiple seeds.** Every completed full-regime run when the matrix was stopped, on the same 3,192 test cases (greedy, unguarded; † = one seed). [RESULTS.md §4.10]

| System | Seeds | ZHR mean (sd) | Coverage | Fact F1 | H2 | H3 | H9 |
|---|---|---:|---:|---:|---:|---:|---:|
| B1 template | 42 | 1.0000† | 0.8525† | 0.9200† | 0† | 0† | 0.903† |
| B2 classifier + template | 42 | 1.0000† | 0.8525† | 0.8769† | 0† | 0† | 0.903† |
| B6 untuned Llama-3.1-8B, zero-shot | 42 | 0.6501† | 0.4948† | 0.5863† | 0.144† | 0.898† | 0.903† |
| S1 graph + facts | 42, 1337, 2024 | 0.9803 (0.0064) | 0.7704 | 0.8621 | 0.019 | 0.038 | 0.903 |
| A1 shuffled graph | 42, 2024 | 0.9759 (0.0062) | 0.7776 | 0.8669 | 0.021 | 0.038 | 0.903 |
| B7 facts only, no graph | 42, 1337 | 0.9853 (0.0124) | 0.7731 | 0.8644 | 0.012 | 0.033 | 0.903 |
| S2 graph only, no facts | 42, 1337, 2024 | 0.0000 (0.0000) | 0.3458 | 0.4015 | 0.605 | 0.992 | 0.903 |
| A2 MLP encoder | 42 | 0.9734† | 0.7758† | 0.8654† | 0.023† | 0.040† | 0.903† |

H2 and H3 are narrative-level numeric and temporal findings; they are not disjoint.
S2 also has H1 (entity fabrication) of 1.000 at each seed. The measured Critical Error
Rate was 0.120 for B6 and zero for the other listed rows under Method A; this does not
rule out errors the extractor missed. [RESULTS.md §4.10]

| Gate 8 seed | S1 probe | A1 probe | Difference | Verdict | Source |
|---|---:|---:|---:|---|---|
| 42 | 0.99487 | 0.99490 | −0.00003 | indistinguishable | [RESULTS.md §4.10] |
| 2024 | 0.99476 | 1.00000 | −0.00524 | indistinguishable | [RESULTS.md §4.10] |
| 1337 | — | — | — | not run: A1 failed its overfit check | [RESULTS.md §4.10] |

**Matched-case generator ablations.** Each comparison uses the same 3,192 test cases and
seed. Differences are comparator minus S1, with 95% case-bootstrap CIs, not across-seed
intervals. Gate 8 instead compares validation-probe supported rates under its own tolerance.
Do not subtract the aggregate rows above: A1 and B7 cover different seed sets.
[RESULTS.md §4.10]

| Comparator vs S1 | Seed | Δ ZHR [95% CI] | Δ coverage [95% CI] | Question |
|---|---:|---|---|---|
| A1 | 42 | −0.0075 [−0.0135, −0.0016] | +0.0114 [+0.0084, +0.0143] | Does the correct graph beat a mismatched graph? |
| A1 | 2024 | −0.0069 [−0.0103, −0.0038] | +0.0062 [+0.0037, +0.0090] | Same, at the second matched seed |
| B7 | 42 | −0.0025 [−0.0066, +0.0016] | +0.0053 [+0.0025, +0.0082] | Do graph tokens help beyond serialised facts? |
| B7 | 1337 | +0.0194 [+0.0138, +0.0251] | +0.0010 [−0.0024, +0.0044] | Same, at the second matched seed |
| A2 | 42 | −0.0056 [−0.0122, +0.0003] | +0.0096 [+0.0070, +0.0121] | Does message passing help beyond a node-local encoder? |

A1 had slightly lower test ZHR but higher coverage at both matched seeds. B7's ZHR
difference changed sign, so the available comparisons did not establish a consistent
benefit over facts only. Those test outcomes do not negate the two completed Gate 8
probe verdicts. S2 tests a different deprivation: without textual facts, every
narrative had at least one detected contradiction at all three seeds, despite partial
coverage. This does not rule out recoverable structural information in the tokens.
[RESULTS.md §§4.9–4.10]

**Efficiency.** The Phase 13 measurements characterise the named components on the benchmark host, not end-to-end performance of all generator systems.

| Measure | Measured value | Scope | Source |
|---|---:|---|---|
| B1 end-to-end p50 / p95 / p99 | 5.4 / 22.1 / 31.5 ms | Phase 13 benchmark, RTX 2050 host | [RESULTS.md §4.8] |
| B2 end-to-end p50 / p95 / p99 | 15.8 / 24.5 / 28.9 ms | Same protocol; B1 p50 varied 5.4–11.2 ms across runs | [RESULTS.md §4.8] |
| Case extraction share of B1 end-to-end latency | 72% | Template pipeline | [RESULTS.md §4.8] |
| B2 peak inference VRAM | 0.025 GB | Reserved device memory | [RESULTS.md §4.8] |
| Guard verification | 1.90 ms | Four candidates; verification only, excluding their generation | [RESULTS.md §4.8] |
| S1 / B7 decode time | 1,615.73 / 1,486.10 s | A4000, batch 8, greedy, 100-case demo-sprint; decode only | [RESULTS.md §4.11] |

**Preliminary first-test-case slice, three seeds.** The following tables concern the first 100 Bronze test records sorted by case ID, not a random test sample. The sprint models were retrained under a reduced-data regime (15% of the training cases, one epoch, Bronze only) at seeds 42, 1337 and 2024, and must not be substituted for the full-regime results above. Method A is the frozen deterministic extractor; the D-123 sweep is a supplementary sensitivity analysis for two negation mechanisms, not a replacement for the measurement instrument. Coverage and claim precision are Method A values. All rows come from one scoring pass and one sweep over it. [RESULTS.md §§4.11, 4.11.1, 4.12.1; artifacts/metrics/sprint/20261213T190917/results.md; artifacts/metrics/negation_sweep/20261213T190929/results.md]

| System | Seed | ZHR, Method A | ZHR with negation sweep | Coverage | Claim precision | Sweep: negated typology / flagged |
|---|---:|---:|---:|---:|---:|---:|
| B1 | — | 1.000 | 1.000 | 0.850 | 1.000 | 0 / 0 |
| S1 graph + facts | 42 | 0.910 | 0.790 | 0.776 | 0.983 | 9 / 5 |
| S1 graph + facts | 1337 | 0.880 | 0.860 | 0.777 | 0.980 | 0 / 2 |
| S1 graph + facts | 2024 | 0.900 | 0.900 | 0.768 | 0.980 | 1 / 0 |
| A1 shuffled graph | 42 | 0.830 | 0.820 | 0.776 | 0.972 | 0 / 4 |
| A1 shuffled graph | 1337 | 0.850 | 0.820 | 0.766 | 0.977 | 0 / 4 |
| A1 shuffled graph | 2024 | 0.870 | 0.860 | 0.762 | 0.974 | 1 / 1 |
| B7 facts only, no graph | 42 | 0.920 | 0.880 | 0.777 | 0.984 | 0 / 5 |
| B7 facts only, no graph | 1337 | 0.860 | 0.840 | 0.777 | 0.974 | 0 / 2 |
| B7 facts only, no graph | 2024 | 0.880 | 0.850 | 0.775 | 0.979 | 1 / 3 |

Each row has n = 100. The last column counts narratives with each negation finding; a narrative can carry both.

| Sprint arm, seeds 42 / 1337 / 2024 | ZHR, Method A, mean (sd) | ZHR with sweep, mean (sd) |
|---|---:|---:|
| S1 graph + facts | 0.897 (0.015) | 0.850 (0.056) |
| A1 shuffled graph | 0.850 (0.020) | 0.833 (0.023) |
| B7 facts only, no graph | 0.887 (0.031) | 0.857 (0.021) |

| Sprint Gate 8 seed | S1 probe | A1 probe | Difference | Verdict |
|---|---:|---:|---:|---|
| 42 | 0.9543 | 0.9579 | −0.0036 | indistinguishable |
| 1337 | 0.9630 | 0.9737 | −0.0107 | indistinguishable |
| 2024 | 0.9592 | 0.9686 | −0.0094 | indistinguishable |

[RESULTS.md §4.11.1; artifacts/metrics/sprint/gate8_sprint_seed{42_20261213T045541,1337_20261213T190929,2024_20261213T190929}.json]

Under the reduced-data regime, Gate 8 is indistinguishable at all three seeds, with A1 numerically ahead each time. Seed-matched paired case-bootstrap comparisons on the slice gave A1 − S1 ZHR differences of −0.080, −0.030 and −0.030 and B7 − S1 differences of +0.010, −0.020 and −0.020. None is significant after Holm adjustment over the 45 seed-matched system pairs; the seed-42 A1 − S1 claim-precision difference, nominally significant when only seed 42 was scored, has adjusted p = 0.282. With the sweep, S1 and B7 are level across seeds. [RESULTS.md §4.11.1]

The audit identified unsupported negations that Method A did not extract as claims, including negated typology and flagged-transaction assertions. The sweep counts only those two mechanisms and does not establish exhaustive error detection. It adds 12 ZHR failures for S1 seed 42, two for seed 1337 and none for seed 2024. S1's negated-typology finding falls from 9 narratives at seed 42 to 0 and 1, so the pronounced seed-42 failure is seed-specific on this slice, not a property of the arm. The negated flagged-transaction finding is different: it occurs in 8 of the 9 trained runs, including every B7 seed, which receives no graph. It therefore reflects reuse of template wording rather than the graph pathway. A negated-typology finding still occurred for S1 seed 2024 without creating an additional ZHR failure, so zero new failures does not mean the mechanism was absent. [RESULTS.md §§4.11.1, 4.12.1; artifacts/metrics/negation_sweep/20261213T190929/results.md]

**Substitute-teacher and judge pilots.** The 300-case Silver pilot discarded 94%.
In the separate 300-narrative Method A/B comparison, only 886 claims matched, with
span F1 of 0.154 and verdict κ of 0.079. Low matching and judge errors prevent treating
this κ as validation. B3h/B4h/B5h are substitute systems, not the registered API arms.
Their sorted-case audit found that cue-rule artifacts inflated contradictions for
wording unlike Bronze; raw pilot ZHR should not be used to rank them against the
Bronze-trained generators. [RESULTS.md §4.12]

### 4.2 Expected results (estimates)

> **Forecasts only.** The ranges and hypotheses below are the estimates already supplied
> in this draft. They are not measurements, confidence intervals, acceptance criteria
> or predictions from a fitted model. Numbers mentioned as evidence are labelled as
> observed. When a comparable scored run exists, add its observed value and provenance
> to §4.1 and retire the matching forecast. Do not substitute results from a different
> substrate, regime or scorer.

The demo-sprint forecasts for seeds 1337 and 2024 have been retired: those rows are now
measured in §4.1.

**Forecasts for blocked experiments.**

![Figure 1. Estimated ZHR only: full-regime A1/B7 reruns 0.97–0.99; Bronze plus Silver S1 0.93–0.99; Silver-trained S2 below 0.10; facts-conditioned Elliptic2 0.90–0.99.](paper_pending_zhr_estimates.svg)

**Figure 1.** These scenarios change seed, training data or substrate; the shared ZHR
scale does not make them head-to-head comparisons. Their blockers and rationale are below.

| Quantity | Status / blocker | Forecast only | Basis and limit |
|---|---|---|---|
| Full-regime A1 seed 1337 and B7 seed 2024, if rerun | Failed overfit checks | ZHR: Fig. 1; A1 Gate 8 indistinguishable | Other full-regime seeds anchor the ZHR estimate; the sprint regime was indistinguishable at all three seeds (§4.1). B7 does not enter Gate 8. |
| S2 (graph only) after Silver training | Silver not built | ZHR: Fig. 1 | Observed H1 of 1.000 at all Bronze-trained seeds. Whether Silver changes recoverability is untested. |
| S1 trained on Bronze + Silver | Silver not built | ZHR: Fig. 1; H9 below observed Bronze test baseline 0.903 only if outputs include more exculpatory context | Greater surface variety could affect both claim extraction and genuine faithfulness. |
| Elliptic2 facts-conditioned generator | Access not requested | ZHR: Fig. 1; coverage below AMLworld's | Fewer available facts change opportunities for H2/H3 and the required-fact denominator. Neither forecast is established across substrates. |
| Silver discard rate with registered teachers | No credentials; spend not authorised | 0.40–0.80 | The substitute pilot's observed 0.94 discard mixes generation and verification effects; stronger teachers do not fix the verifier. |
| Method A/B claim-verdict κ with registered judge | Not run | 0.20–0.50 | Observed substitute κ was 0.079; stronger judging need not fix segmentation. |
| Human-study ordinal Krippendorff α | Ethics application not submitted | 0.50–0.70 | Planning assumption, not derived from project ratings. |
| Human-study system ranking | No recruited participants | Template and trained arms close on accuracy; trained arms preferred on readability; neither fixes H9 | Observed H9 parity motivates the omission hypothesis. No observed readability or accuracy ratings support the forecast. |

### 4.3 Exhibits to carry into the paper

| Exhibit | Placement and reporting decision | Evidence status |
|---|---|---|
| Corpus accounting and coverage | Main table: split-manifest vs eligible records; list exclusion reasons, tier/substrate status and available fields. Show coverage by typology with per-category `n` and required-field counts. | Bronze counts and coverage measured; Silver pilot only; Gold and Elliptic2 pending. |
| Encoder performance and ablations | Compact table: six encoders, edge-feature/positional-encoding/loss effects and matched intervals. Add a precision–recall curve only for matched test cases; give prevalence, positive count, threshold policy and precision at an investigator-relevant recall or review budget. | Aggregate effects measured. Curves and operating points need archived predictions or a reproducible rescore. |
| Narrative comparison and graph contribution | Main faithfulness table plus a paired-effect plot centred at zero for A1−S1, B7−S1 and A2−S1, faceted by seed with case-bootstrap intervals. Put probe supported rates and attention/gate traces in a separate diagnostic panel. | Paired effects in §4.1. Keep the ordered sprint slice in its own sensitivity exhibit; do not pool it with the full regime. |
| Error profile and scorer audit | Show H1–H9 by system, with H9 in a separate omission panel and Critical Error Rate highlighted. Include claim counts, unverifiable share and zero-claim count. Pair Method A and sweep ZHR on the same cases; show adjudicated examples of missed negation, false-positive cues and material omissions. | Method A and limited sweep measured; independent adjudication and taxonomy validation incomplete. |
| Corpus yield and human usefulness | Silver acceptance flow by teacher, stratum and repair round; human-study table for accuracy, completeness, time to usable draft, edit distance, filing judgement and rater agreement. Report effects and uncertainty against B1. | Substitute pilot only for Silver; human outcomes and Gold-only overlap metrics not measured. |
| Guard and deployment trade-offs | Appendix: raw vs guarded quality, acceptance/abstention, end-to-end latency, throughput, peak reserved VRAM and cost per usable draft. Record hardware, batch size, token and call counts, and local/API cost assumptions. | B1/B2 measured end to end; sprint decode and guard verification are partial measurements, not an end-to-end A5 result. |

Keep external results in the literature comparison, not in an Aletheia leaderboard.
The forecast figure is a planning aid; replace it with measured exhibits before
submission rather than styling estimates as results.

## 5. Discussion and Limitations

The principal architectural finding is a negative one. Under the evaluated Bronze-only regime, the graph-conditioned generator does not establish an advantage over the shuffled-graph control on the prespecified Gate 8 probe. Low attention to the graph soft tokens and the nearly unchanged fusion gate support the narrower interpretation that the seed-42 model made little effective use of that pathway. The reduced-data sprint regime repeats the verdict at three seeds, with the shuffled control numerically ahead at each and the fusion gate again close to its initial value. The result is not evidence that transaction graphs contain no useful information, nor that every possible fusion strategy must fail. It concerns this architecture, training regime, prompt and evaluation procedure. In particular, the serialised facts supplied alongside the graph offer a plausible alternative source for the generated content. The facts-only baseline and the graph-only arm provide complementary evidence, but neither establishes a causal explanation for every individual output. [RESULTS.md §§4.9–4.10, 4.11.1]

The strong MLP control further constrains claims about structural contribution. It achieves approximately 0.80 test AUC-PR without message passing, while the primary GATv2 improves on it by approximately 0.070. This margin, rather than the full encoder score, is the relevant comparison when discussing the incremental value of message passing over node-local information. GIN and the graph transformer also outscore GATv2 in the original analysis, and a later replication changes the significance of the transformer comparison. These findings caution against presenting the selected encoder as universally optimal. Encoder classification and narrative faithfulness are distinct tasks; improvement in the former does not itself establish improvement in the latter. [RESULTS.md §§4.5, 4.9]

The H9 results expose a limitation of treating unsupported assertions as the sole measure of narrative safety. Bronze can have perfect measured ZHR while omitting exculpatory information in most narratives. On the full test split, the same omission rate and cases appear across the template and the evaluated learned arms, consistent with the training corpus passing on its own blind spots. A fluent draft can consequently be factually supported in what it says while presenting a one-sided account of a case. H9 is an operationalised omission measure, not proof that every omission changes an investigator's decision; that question requires human evaluation. [RESULTS.md §§4.1–4.2, 4.9]

The measurement instrument also has limits. Method A can miss negated assertions because they do not become claims for checking. The supplementary sweep lowers the seed-42 S1 slice ZHR, but that drop does not recur at seeds 1337 and 2024, and the sweep covers only two specific mechanisms and is not a complete correction. Conversely, an audit of substitute-teacher outputs found cue-rule false positives and vocabulary bindings that do not always match ordinary English. The substitute Method B pilot showed weak agreement and difficult claim alignment, so the two methods cannot yet be treated as interchangeable independent validation. These findings qualify both high and low Method A scores, particularly when a system's phrasing differs from Bronze. [RESULTS.md §§4.12–4.12.1]

The preliminary slice is small, ordered by case ID rather than randomly sampled, and evaluated after reduced-data retraining. Its uncertainty and selection limit generalisation, and its values should not be pooled with the full-test results as though only sample size changed. The measured results also come from one synthetic substrate. AMLworld supplies complete simulated ground truth, but its distributions and template narratives do not establish performance on real financial investigations or real SARs. Elliptic2 access has not been requested, and its anonymised, partially labelled Bitcoin subgraphs support a different set of facts. Transfer would require respecting those availability differences rather than filling missing amounts or timestamps. [RESULTS.md §§4.9, 4.11; CLAUDE.md §§2, 9]

Finally, neither Gold reference quality nor investigator decision-making has been validated with recruited human participants. Demographic fairness cannot be inferred from these substrates. Aletheia is therefore a research instrument for draft assistance, not a basis for autonomous filing, account action or a determination of guilt. Human review is necessary but cannot be presumed sufficient to detect omissions, particularly when the omitted evidence is not visible to the reviewer. [CLAUDE.md §9; docs/ETHICS.md §§1–4]

### 5.1 Future work, in priority order

1. **Validate the measurement before ranking generators.** Start the ethics submission,
   annotator recruitment planning and Elliptic2 access request in parallel. Design a
   blinded, independently adjudicated claim set stratified by system, typology and
   phrasing, including the planned 200 taxonomy examples and clean controls. Include
   negation, field/subject binding, currency spans, unavailability, mixed currencies
   and material exculpatory facts. Report boundary precision/recall and span F1, verdict
   confusion and per-class recall, matched-claim κ with its denominator, narrative-level
   missed-contradiction and false-alarm rates, and H9 materiality agreement. Run the
   registered Method B only after spend approval. Preserve Method A and the D-123 sweep;
   version any revised evaluator and show matched sensitivity results before changing
   headline scores.
2. **Complete the matched graph comparisons.** Finish full-regime A1 seed 1337 and B7
   seed 2024 after the overfit checks pass.
   Pair by seed and case ID; keep the registered Gate 8 rule and raw decoding unchanged.
   Test resampling sensitivity to account or stream dependence if cases share evidence.
   To investigate why graph inputs have not helped consistently, explore fixed-checkpoint
   mean-token swaps, a projector-matched graph-independent prefix and probes for
   recoverable structural facts. Report these separately from the registered comparisons.
3. **Audit Silver selection and test an omission-focused baseline.** Adjudicate pilot
   discards to separate real omissions or contradictions from slot-alignment and
   vocabulary problems. Run the registered teacher dry run after authorisation; report
   outcomes by teacher, typology, label status and repair round, including final harness
   exclusions. If usable Silver is built, compare Bronze-only and Bronze+Silver on the
   same held-out cases with matched training budgets. Separately compare B1 with a
   template variant that includes applicable exculpatory facts. Check whether it improves
   H9 without sacrificing precision, coverage or readability.
4. **Obtain Gold and measure investigator impact.** Keep Gold independent of generated
   text and out of training. After ethics approval, recruitment and availability of the
   planned study arms, use the existing blinded protocol and anchor block. Report ordinal
   agreement, repeat-item reliability, time to a usable draft, edit burden and filing
   judgement. Test whether automated faithfulness and H9 track human judgement. Use
   overlap scores only against Gold and as secondary diagnostics.
5. **Test transfer and realistic detector operation.** Once access is granted, report
   Elliptic2 separately, including fact eligibility, unavailable-field assertion rates
   and coverage on shared applicable facts. A higher ZHR with fewer checkable claims is
   not by itself transfer evidence. On AMLworld, report precision at a realistic review
   budget and disclose positive prevalence; audit whether labels reflect activity after
   the case window. Neither analysis establishes demographic fairness or filing readiness.
6. **Complete the other registered ablations and cost checks.** Compare B8 (F1, ungated
   MLP projector), S1 (F2), A3_F3 (linear) and A3_F4 (Perceiver) without counting B8
   twice. A4 tests encoder unfreezing; A5 tests guarded decoding separately from raw S1,
   including generation cost and abstentions. A6 tests decoder-family generality once
   the compatibility blocker is resolved. Retain failed runs and mark single-seed rows.

## 6. Conclusion

Aletheia investigates the generation and evaluation of suspicious-activity narratives from transaction subgraphs. Its contribution lies in constructing a paired graph–narrative corpus and a measurement framework, rather than proposing a novel graph-to-language-model fusion architecture. The Bronze corpus supplies deterministic, fact-linked narratives; the bidirectional fact layer supports both construction and checking; and the evaluation separates per-narrative Zero-Hallucination Rate from exculpatory omission. Independent calibration is essential because verifying claims derived from an erroneous record against that same record cannot reveal the original extraction error.

The measurements show why this separation matters. Bronze is faithful by construction under the instrument yet frequently omits exculpatory context. The evaluated learned system does not improve on the template's full-test faithfulness or coverage, and the seed-42 fusion comparison is indistinguishable from its shuffled-graph control on the registered probe. A second completed full-regime seed yields the same Gate 8 verdict, and the reduced-data regime is indistinguishable at all three seeds; the missing full-regime seed still prevents a three-seed conclusion for the main regime. The strong no-message-passing encoder and the facts-only generator baseline reinforce the need for substantive controls before attributing benefits to graph structure. These are findings about the tested configurations, not a general impossibility result. [RESULTS.md §§4.1–4.2, 4.5, 4.9–4.10]

The preliminary negation audit also demonstrates that a measurement framework must itself remain an object of scrutiny. The supplementary sweep reveals assertions missed by the frozen claim extractor, while other audits expose attribution and language-interpretation errors. Its results cannot substitute for comprehensive human adjudication or a validated independent extractor. The next empirical steps are to complete missing matched-seed comparisons, evaluate verified Silver training under the registered teacher protocol, obtain human-authored Gold narratives and conduct the decision-setting study after ethics approval and recruitment. Real-data transfer additionally depends on obtaining access to Elliptic2 and preserving its distinct fact-availability constraints. [RESULTS.md §§4.10, 4.12–4.12.1; CLAUDE.md §9]

Until those steps are complete, the appropriate claim is bounded: this work provides a reproducible synthetic corpus and a critical evaluation instrument that can reveal both fabricated assertions and omitted context. It does not establish that graph-conditioned drafts are ready for operational SAR filing or that investigator outcomes improve. The negative fusion result and the template's omissions are retained because they define the evidence that future systems must address.

## References

Taken from `docs/RELATED_WORK.md` §6, which records how each was verified.

- Altman, E. et al. *Realistic Synthetic Financial Transactions for Anti-Money Laundering
  Models.* NeurIPS Datasets & Benchmarks, 2023. arXiv:2306.16424
- Egressy, B. et al. *Provably Powerful Graph Neural Networks for Directed Multigraphs.*
  AAAI 2024. arXiv:2306.11586
- Bellei, C. et al. *The Shape of Money Laundering: Subgraph Representation Learning on the
  Blockchain with the Elliptic2 Dataset.* KDD MLF 2024. arXiv:2404.19109
- He, X. et al. *G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding
  and Question Answering.* NeurIPS 2024. arXiv:2402.07630
- Perozzi, B. et al. *Let Your Graph Do the Talking: Encoding Structured Data for LLMs*
  (GraphToken). arXiv:2402.05862
- Chen, R. et al. *LLaGA: Large Language and Graph Assistant.* arXiv:2402.08170
- Uddin, M. N. *SCAFDS: Edge-Feature Graph Attention for Interbank Fraud Detection with
  Attribution-Grounded SAR Generation.* arXiv:2605.18913v1, 2026 (original preprint)
- Pirmorad, E. *Exploring the In-Context Learning Capabilities of LLMs for Money
  Laundering Detection in Financial Graphs.* arXiv:2507.14785, 2025
- *Co-Investigator AI: The Rise of Agentic AI for Smarter, Trustworthy AML Compliance
  Narratives.* arXiv:2509.08380, 2025
- *Regulatory Graphs and GenAI for Real-Time Transaction Monitoring and Compliance
  Explanation in Banking.* arXiv:2506.01093, 2025
- US12469007B2, Actimize Ltd — automatic two-part SAR generation from tabular data
- US12536544B2, Actimize Ltd — automated SAR narrative validation using generative AI

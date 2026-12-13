# Aletheia: Evidence-Grounded Suspicious Activity Report Generation from Transaction Graphs

> **Draft status (13 December 2026).** Working draft for *Expert Systems with Applications*.
> Every measured number carries a bracketed pointer to the repository record it comes from
> (`RESULTS.md`, `CLAUDE.md`, `PHASE_LOG.md`, `DECISIONS.md` or a metrics file under
> `artifacts/`). **Section 4.2 contains expected results: these are estimates, not values
> obtained from experimentation.** `[CITATION NEEDED]` marks a claim whose reference is not
> yet in `docs/RELATED_WORK.md`.

## Abstract

Anti-money-laundering systems increasingly use transaction graphs to identify suspicious activity, but a detection score is not an investigator-ready explanation. Aletheia addresses the subsequent drafting task: generating a Suspicious Activity Report (SAR) narrative from a flagged transaction subgraph while making its evidential limitations explicit. Its primary contributions are a paired graph–narrative corpus and a bidirectional fact layer that supports corpus construction and faithfulness evaluation. Deterministic Bronze narratives are available; verified Silver rewrites and human-authored Gold narratives remain pending. The measurement framework distinguishes supported, contradicted and unverifiable assertions, reports a per-narrative Zero-Hallucination Rate, and separately measures omission of exculpatory context. A GATv2 encoder, projection layer and QLoRA-adapted Llama-3.1-8B serve as the system under test, not as a novel fusion architecture. In a single-seed pilot, the graph-conditioned system was indistinguishable from a shuffled-graph control on the prespecified probe, although small differences occurred in individual test metrics. [RESULTS.md §4.9] The template corpus also exhibits substantial exculpatory omission despite its construction from recorded facts. [RESULTS.md §4.2] Additional runs, human validation and real-substrate evaluation remain incomplete. Section 4 separates measured results from estimates and identifies unavailable results rather than treating them as zero.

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

The remainder of the paper is organised as follows. Section 2 reviews the relevant detection, graph-to-text, faithfulness and SAR-drafting literature. Section 3 presents the methodology. Section 4 reports results and distinguishes measured values from estimates and pending evaluations. Section 5 discusses limitations and implications for use, and Section 6 concludes.

## 2. Literature Review

### 2.1 Graph-based anti-money-laundering detection

Financial transactions naturally form directed, attributed graphs: accounts or other units participate in transactions, and relationships may carry amounts, times and institutional context. Graph learning can use both local features and relations among transactions to identify patterns that are difficult to describe through isolated records. The benchmark landscape nevertheless contains distinct prediction units and labelling regimes. A score for an edge-level detector cannot automatically be compared with a score for classifying an extracted case, still less with a measure of the truthfulness of a generated narrative.

AMLworld provides realistic synthetic financial transactions with labelled laundering patterns and is a useful development substrate when ground truth and transaction attributes are required (Altman et al., 2023). Its synthetic nature enables more complete access to generating labels than is ordinarily available for real financial activity, but it also limits claims about performance on real institutions. Studies of directed multigraphs show the importance of how models represent direction, multiple edges and edge-associated information (Egressy et al., 2024). Those detection results motivate strong graph encoders and appropriate ablations; they do not themselves establish that a detector can produce a faithful explanatory report.

The Elliptic line of work motivates evaluation on real cryptocurrency activity. Elliptic2 focuses on subgraph representation learning over anonymised Bitcoin clusters, with labels attached to subgraphs rather than individual accounts (Bellei et al., 2024). This distinction has linguistic consequences: a labelled subgraph does not license the assertion that every node is individually illicit. Nor do anonymised features license invented real-world entity types. Aletheia's Elliptic2 pathway is designed to withhold facts that the substrate does not supply, but access has not been obtained and no Elliptic2 evaluation is reported here. [CLAUDE.md §9] The original Elliptic benchmark is also used in work on graph-based compliance explanations, although it is not interchangeable with Elliptic2's subgraph task (*Regulatory Graphs and GenAI*, 2025).

Benchmark comparisons require care about prevalence and metric. The Elliptic2 results discussed by Bellei et al. include micro-averaged classification measures and precision–recall measures, which respond differently to class imbalance. Likewise, a transaction-level minority-class F1 on AMLworld is not directly comparable to case-level area under the precision–recall curve (AUC-PR), even if both use the same underlying synthetic dataset (Altman et al., 2023; Egressy et al., 2024). For narrative generation, the unit changes again: a convincing detector score says nothing by itself about whether a particular sentence is supported, whether it omits mitigating context, or whether the information needed to substantiate it was present at all.

Language models have also been applied directly to financial-graph detection. The Vanguard Group (2025) serialise subgraphs into text and investigate in-context learning on AMLworld typologies. This is an important baseline for representing a graph as text, but the task is detection and the study does not establish narrative faithfulness. In Aletheia, a facts-only language-model baseline similarly asks whether graph tokens contribute beyond a textual representation; it is a control on the generation claim rather than a direct reproduction of the detection study.

### 2.2 Graph-to-text generation and graph-conditioned LLMs

Aletheia draws on an established body of work connecting structured graphs to language models. GraphToken encodes graph information into a fixed number of token embeddings supplied to a language model (Perozzi et al., 2024). LLaGA constructs structure-aware sequences and projects graph-derived representations into the language model's embedding space (Chen et al., 2024). GraphGPT combines a text-grounded graph encoder with a projector to produce graph tokens [CITATION NEEDED]. Graph2Token similarly maps molecular graph representations into language-model token space [CITATION NEEDED]. G-Retriever combines graph retrieval and graph encoding with a language model for textual graph understanding and question answering (He et al., 2024).

These systems differ in their graphs, training objectives and interfaces, but their common principle is directly relevant: a learned representation of a graph can be presented to a language model through a projection or soft prompt. Aletheia's GATv2–projector–language-model pathway belongs to this family. Neither the presence of a projector nor the use of graph-derived soft tokens is claimed as a new architecture. The domain adaptation to account-level SAR narratives, the available fact record, and the controlled evaluation of whether graph information is used are the aspects investigated here.

Representation-level conditioning and textual serialisation have different affordances. Soft tokens may compress structural information and allow the model to consume a learned graph representation without spelling out every edge. A serialised fact record, by contrast, makes particular observed values directly available in text and can be checked field by field. Compression does not guarantee that exact identifiers, amounts or temporal facts are recoverable, while serialisation may dominate the model's behaviour when both pathways are present. Thus a model that produces a plausible narrative after receiving graph tokens has not demonstrated that it used the correct graph. A derangement control, in which graph tokens are associated with different cases, tests this dependence more directly; a facts-only control tests whether the graph pathway is needed at all.

G-Retriever is also pertinent to evaluation, not only architecture. He et al. (2024) consider validity of generated graph-related outputs at the level of nodes, edges and fully valid outputs. The existence of a fully valid output criterion means that an all-or-nothing output-level measure is not unique to Aletheia. Our use of ZHR is instead a domain-specific operationalisation for automatically extracted SAR claims, supplemented by separate reporting of unverifiable claims and omitted exculpatory facts. Scores from a graph question-answering benchmark, a deterministic template and a learned SAR generator cannot be treated as directly comparable evidence of task performance merely because their metrics share a binary form.

### 2.3 Faithfulness and hallucination evaluation in data-to-text and LLM generation

Data-to-text generation raises a distinction between the quality of a sentence and its agreement with its source. A fluent account may introduce a plausible but unsupported fact; an exact-looking numerical statement can be wrong in a way that materially changes the case. Surface overlap with a reference is therefore an incomplete measure of faithfulness. Reference-based and semantic similarity metrics are useful for aspects of phrasing, but the present task additionally requires claims to be checked against the evidence from which a report is drafted. [CITATION NEEDED]

The reviewed literature provides several relevant but non-equivalent approaches. G-Retriever evaluates structural validity in graph-related generation (He et al., 2024). SCAFDS uses attribution-grounded inputs for SAR generation and reports assertion traceability to numerical pipeline outputs (Uddin, 2026). Its traceability criterion asks whether assertions can be linked to the system's evidence; Aletheia's fact checker asks whether an extracted claim is supported, contradicted or unverifiable against a structured case record. These approaches should not be conflated: an attribution that explains a detector's prediction is not, by itself, a verification of every factual statement in a generated report.

Aletheia makes the narrative, rather than the individual claim alone, an important unit of assessment. ZHR records the proportion of narratives without detected contradictory claims; it is reported with the number of narratives containing no extracted claims, because an empty extraction must not be mistaken for a faithful report. The measure is bounded by claim-extraction sensitivity and by what the underlying fact record can establish. In particular, absence of a detected contradiction is not equivalent to universal support: unverifiable claims are reported separately, as are coverage and critical errors. A narrative may also be technically accurate in what it asserts while failing to present a salient countervailing fact.

This motivates H9, omission of exculpatory context, as distinct from assertion-level hallucination. Its interpretation depends on a salience definition and on whether a fact is materially relevant, so automated detection is not a substitute for human adjudication. The Bronze result illustrates the difference between these axes: a deterministic narrative derived from recorded values can exhibit high assertion faithfulness and still omit material context. [RESULTS.md §§4.1–4.2] Independent calibration is equally important. If a renderer and checker agree because both rely on the same mistaken extraction, their agreement does not validate the extracted facts; an independent oracle addresses this failure mode without eliminating the need to assess claim-extractor sensitivity.

### 2.4 Explainability for financial-crime models and automated SAR drafting

Explainability in financial crime ranges from feature or network attribution to natural-language accounts of suspicious activity. These outputs serve different purposes. An attribution describes how model inputs relate to a prediction; a SAR draft must describe case evidence accurately, distinguish observed facts from inference, and avoid turning suspicion into proof. Such a draft remains an investigator aid rather than an autonomous regulatory filing. The need for an evidential record is especially acute when the underlying data are incomplete or when a case captures only part of a wider transaction pattern.

SCAFDS is the closest work identified in the reviewed literature and must be distinguished rather than treated as absent. Uddin (2026) combines edge-feature graph attention for interbank fraud detection with attribution-grounded SAR generation. Its unit is an institution-level interbank graph, whereas Aletheia investigates account-level transaction subgraphs. SCAFDS conditions generation through an attribution-based suppression mechanism; Aletheia evaluates a structured fact record and a graph-token interface. Both connect graph detection with narrative generation, and SCAFDS already grounds a SAR narrative in detector output. Our claim is therefore not priority for graph-conditioned SAR drafting or for detector-grounded narratives.

Other work illustrates the breadth of the emerging field. *Co-Investigator AI* (2025) explores agentic SAR drafting and expert assessment, while *Regulatory Graphs and GenAI* (2025) considers GNN- and language-model-based compliance explanations. As described in the reviewed sources, neither reports a quantified hallucination rate for its narratives. This does not show that such systems are unfaithful; it identifies a difference between demonstrating an approach to drafting and measuring specific evidential failure modes. Prior patent documents also describe automatic SAR generation from tabular data and generative-AI-based validation against structured SAR data (Actimize, US12469007B2; Actimize, US12536544B2). These are relevant prior art, not evidence that the particular graph–fact evaluation presented here is architecturally unprecedented.

### 2.5 Gap statement

The literature reviewed here establishes useful components: financial-graph detection, learned graph-to-language interfaces, graph validity evaluation, attribution-grounded SAR generation and automated narrative validation. It does not, in the sources identified by our search, supply a public paired transaction-graph and SAR-narrative corpus with the tiered construction and common checking framework proposed here. Nor did we identify a study combining a two-way fact layer with independent-oracle calibration, per-narrative ZHR, explicit H9 exculpatory-omission measurement, and a deranged graph-token control for SAR generation. This is a bounded statement about the reviewed literature, not proof that no unpublished or unsearched work exists.

The gap is not that previous authors neglected to use a graph projector, to assess any all-or-nothing output validity, or to ground SAR text in detector outputs: those precedents exist. It is the joint problem of constructing available evidence–narrative pairs, measuring both assertion errors and missing counterevidence against an independently calibrated instrument, and testing whether the correct graph adds value beyond textual facts. Aletheia addresses that problem with a partly realised corpus and an experimental framework whose negative and pending results are integral to the interpretation.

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

> **Reading guide. Section 4.1 reports values measured so far. Section 4.2 reports expected results, which are estimates and not values obtained from experimentation.**

### 4.1 Measured so far

**Corpus faithfulness.** Bronze is deterministic and renders from the fact record; its perfect measured Zero-Hallucination Rate (ZHR) is therefore a regression property of the corpus and instrument, not evidence of learned generation quality. ZHR and H9 answer different questions: the former concerns detected contradicted assertions, whereas the latter concerns omitted exculpatory information.

| Bronze corpus measure | Measured value | Source |
|---|---:|---|
| Narratives | 15,707 | [RESULTS.md §4.1] |
| ZHR | 1.0000 | [RESULTS.md §4.1] |
| Claims scored / supported | 296,196 / 296,196 | [RESULTS.md §4.1] |
| Contradicted / unverifiable claims | 0 / 0 | [RESULTS.md §4.1] |
| Narratives with no extracted claims | 0 | [RESULTS.md §4.1] |
| H9, per-narrative exculpatory omission | 0.9179 | [RESULTS.md §4.2] |

The independent Phase 4 harness counted 296,195 claims rather than 296,196; these counts arise from different extractors and should not be conflated. [RESULTS.md §4.1]

**Encoder performance.** The following are test AUC-PR means and reported standard deviations across seeds; the ablation effects are those reported by the original encoder analysis.

| Encoder arm or ablation | Test AUC-PR or effect | Interpretation | Source |
|---|---:|---|---|
| Graph transformer | 0.8877 ± 0.0190 | Above GATv2, not significant in the original analysis | [RESULTS.md §4.5] |
| GIN | 0.8801 ± 0.0056 | Above GATv2, not significant | [RESULTS.md §4.5] |
| GATv2 | 0.8720 ± 0.0136 | Primary encoder | [RESULTS.md §4.5] |
| MLP control, without message passing | 0.8017 ± 0.0407 | Strong node-local control | [RESULTS.md §4.5] |
| GATv2 minus MLP | +0.070 | Excludes zero at each seed | [RESULTS.md §4.5] |
| Edge-feature contribution | +0.114 | Significant | [RESULTS.md §4.6] |
| Positional-encoding contribution | +0.002 | Not significant | [RESULTS.md §4.6] |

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

| System | Seeds | ZHR mean (sd) | Coverage | Fact F1 | H9 | Source |
|---|---|---:|---:|---:|---:|---|
| B1 template | 42 | 1.0000† | 0.8525† | 0.9200† | 0.903† | [RESULTS.md §4.10] |
| B6 untuned Llama-3.1-8B, zero-shot | 42 | 0.6501† | 0.4948† | 0.5863† | 0.903† | [RESULTS.md §4.10] |
| S1 graph + facts | 42, 1337, 2024 | 0.9803 (0.0064) | 0.7704 | 0.8621 | 0.903 | [RESULTS.md §4.10] |
| A1 shuffled graph | 42, 2024 | 0.9759 (0.0062) | 0.7776 | 0.8669 | 0.903 | [RESULTS.md §4.10] |
| B7 facts only, no graph | 42, 1337 | 0.9853 (0.0124) | 0.7731 | 0.8644 | 0.903 | [RESULTS.md §4.10] |
| S2 graph only, no facts | 42, 1337, 2024 | 0.0000 (0.0000) | 0.3458 | 0.4015 | 0.903 | [RESULTS.md §4.10] |
| A2 MLP encoder | 42 | 0.9734† | 0.7758† | 0.8654† | 0.903† | [RESULTS.md §4.10] |

| Gate 8 seed | S1 probe | A1 probe | Difference | Verdict | Source |
|---|---:|---:|---:|---|---|
| 42 | 0.99487 | 0.99490 | −0.00003 | indistinguishable | [RESULTS.md §4.10] |
| 2024 | 0.99476 | 1.00000 | −0.00524 | indistinguishable | [RESULTS.md §4.10] |
| 1337 | — | — | — | not run: A1 failed its overfit check | [RESULTS.md §4.10] |

With the facts in the prompt the graph adds nothing measurable: S1, A1, B7 and A2 sit within 0.97–0.99 ZHR and 0.77–0.78 coverage, and the paired differences change sign across seeds. Without the facts the graph tokens cannot carry the case: S2 contradicts the record in every narrative at every seed. [RESULTS.md §4.10]

The prespecified probe comparison classified S1 and A1 as **indistinguishable** at seed 42. This is a conclusion about the specified tolerance, not a claim that every paired test-split difference is exactly zero; some small paired differences were statistically detectable. A separate full-regime comparison at seed 2024 also returned indistinguishable, while seed 1337 lacked a completed A1 run in the recorded snapshot. [RESULTS.md §§4.9–4.10]

**Efficiency.** The Phase 13 measurements characterise the named components on the benchmark host, not end-to-end performance of all generator systems.

| Measure | Measured value | Scope | Source |
|---|---:|---|---|
| Case extraction share of B1 end-to-end latency | 72% | Template pipeline | [RESULTS.md §4.8] |
| B2 peak inference VRAM | 0.025 GB | Reserved device memory | [RESULTS.md §4.8] |
| Guard verification | 1.90 ms | Four candidates; verification only, excluding their generation | [RESULTS.md §4.8] |

**Preliminary first-test-case slice.** The following table concerns the first 100 Bronze test records sorted by case ID, not a random test sample. The sprint models were retrained under a reduced-data regime and must not be substituted for the full-regime results above. Method A is the frozen deterministic extractor; the D-123 sweep is a supplementary sensitivity analysis for two negation mechanisms, not a replacement for the measurement instrument. Coverage and claim precision are Method A values. [RESULTS.md §§4.11, 4.12.1; artifacts/metrics/sprint/20261213T134733/results.md; artifacts/metrics/negation_sweep/20261213T134742/results.md]

| System | n | ZHR, Method A | ZHR with negation sweep | Coverage | Claim precision | Source |
|---|---:|---:|---:|---:|---:|---|
| B1 | 100 | 1.000 | 1.000 | 0.850 | 1.000 | [artifacts/metrics/sprint/20261213T105502/results.md; artifacts/metrics/negation_sweep/20261213T134742/results.md] |
| S1, seed 42 | 100 | 0.910 | 0.790 | 0.776 | 0.983 | [artifacts/metrics/sprint/20261213T134733/results.md; artifacts/metrics/negation_sweep/20261213T134742/results.md] |
| S1, seed 1337 | 100 | 0.880 | 0.860 | 0.777 | 0.980 | [artifacts/metrics/sprint/20261213T134733/results.md; artifacts/metrics/negation_sweep/20261213T134742/results.md] |
| S1, seed 2024 | 100 | 0.900 | 0.900 | 0.768 | 0.980 | [artifacts/metrics/sprint/20261213T134733/results.md; artifacts/metrics/negation_sweep/20261213T134742/results.md] |
| A1, seed 42 | 100 | 0.830 | 0.820 | 0.776 | 0.972 | [artifacts/metrics/sprint/20261213T134733/results.md; artifacts/metrics/negation_sweep/20261213T134742/results.md] |
| B7, seed 42 | 100 | 0.920 | 0.880 | 0.777 | 0.984 | [artifacts/metrics/sprint/20261213T134733/results.md; artifacts/metrics/negation_sweep/20261213T134742/results.md] |

The audit identified unsupported negations that Method A did not extract as claims, including negated typology and flagged-transaction assertions. The sweep counts only those two mechanisms and does not establish exhaustive error detection. It adds 12 failures for S1 seed 42, two for seed 1337, and none for seed 2024; the pronounced seed-42 typology-negation failure thus appears seed-specific on this slice, not a demonstrated property of every seed. A negated-typology finding still occurred for seed 2024 but did not create an additional ZHR failure, so zero new failures does not mean the mechanism was absent. [RESULTS.md §4.12.1; artifacts/metrics/negation_sweep/20261213T134742/results.md]

### 4.2 Expected results (estimates)

> **Every value in this subsection is an estimate made before the experiment finished. None of it is a value obtained from experimentation, and none is a confidence interval.** Each range is the authors' forecast from the measured evidence in its Basis column; the measured value replaces it once the run completes.

**Runs in progress (demo-sprint regime, first 100 test cases).** The seed-1337 and seed-2024 A1 and B7 runs were training when this draft was written (13 December 2026); their results replace these rows.

| Quantity | Status | Expected (estimate) | Basis |
|---|---|---|---|
| Sprint Gate 8 verdict, seeds 1337 and 2024 | A1 runs training | Indistinguishable at both seeds (\|S1 − A1\| probe difference < 0.02) | Every Gate 8 comparison so far is indistinguishable (full regime seeds 42 and 2024; sprint seed 42). The S1 seed-1337 run again holds its fusion gate at 0.62 with an attention lift of about 0.04, so the model is still ignoring its soft tokens. |
| A1 ZHR (Method A), seeds 1337 and 2024 | Training | 0.82–0.92 | A1 seed 42 scored 0.83; S1 scores 0.88–0.91 at three seeds. If the graph is ignored, a wrong graph should cost little. |
| B7 ZHR (Method A), seeds 1337 and 2024 | Queued | 0.86–0.94; with the negation sweep 0.84–0.92 | B7 seed 42 scored 0.92, and 0.88 with the sweep; full-regime B7 is 0.985 (sd 0.012), the highest learned row. |
| Negated-typology sweep hits per run, non-42 seeds | Partly measured (S1: 0 at seed 1337, 1 at seed 2024) | 0–2 per 100 narratives | The 9 hits at S1 seed 42 have not recurred at other seeds; the negated-flag mechanism (2–5 per run) appears in four of the five trained runs scored so far (none at S1 seed 2024). |
| Three-seed S1 − A1 ZHR difference on the slice | Pending A1 | Within ±0.05, sign varying by seed | The full-regime paired differences change sign across seeds; at n = 100 one narrative moves ZHR by 0.01. |

**Pending work blocked on inputs.**

| Quantity | Status | Expected (estimate) | Basis |
|---|---|---|---|
| Full-regime A1 seed 1337 and B7 seed 2024, if rerun | Failed overfit checks | ZHR 0.97–0.99; Gate 8 indistinguishable | Measured full-regime rows for the same arms at other seeds lie in 0.97–0.99. |
| S2 (graph only) after Silver training | Not run | ZHR below 0.10 | S2 has entity-fabrication (H1) rate 1.000 at every seed: pooled soft tokens cannot carry account identifiers, and a change of curriculum does not widen that bottleneck. |
| S1 trained on Bronze + Silver | Silver not built | ZHR 0.93–0.99; H9 below the 0.903 Bronze floor only if Silver rewrites state the exculpatory facts | Bronze-trained S1 reaches 0.98; rewrites add surface variety, which raises the chance of unaligned or contradicted values. |
| Silver discard rate, registered frontier teachers | Not run (no credentials) | 0.40–0.80 | The substitute-teacher pilot discarded 0.94 (Haiku 0.973, Terra 0.907), partly through cue-rule false positives and vocabulary bindings found in the audit. Stronger teachers should reduce real violations, but not those gate artefacts. |
| Method A/B verdict κ, frontier judge | Not run | 0.20–0.50 | The substitute pilot measured 0.079, driven by claim-segmentation mismatch and judge errors. A stronger judge addresses the second cause, not the first. |
| Elliptic2 ZHR for a facts-conditioned generator | Access not requested | 0.90–0.99, with coverage below AMLworld's | Elliptic2 has no amounts, currencies or real timestamps, so the H2/H3 numeric and temporal errors that dominate learned-system failures on AMLworld have fewer facts to attach to. |
| Inter-rater agreement in the human study (ordinal Krippendorff α) | Ethics not applied for | 0.50–0.70 | Forecast for expert ordinal ratings on an anchor block; it is not derived from any rating in this project. |
| Human-study ranking of systems | Not run | Template and trained arms rated close on accuracy; trained arms preferred on readability; neither fixes H9 | Learned systems reproduce the template's omissions on identical cases (H9 0.903 everywhere). |

The substitute-teacher pilot is evidence about that pilot, not the registered teacher configuration: it reported a 0.94 discard rate and separately reported pooled Method A/B verdict κ of 0.079, with substantial limitations in claim matching and judge reliability. These are observed pilot values, not estimates of the eventual registered outcomes. [RESULTS.md §§4.12, 4.12.1]

## 5. Discussion and Limitations

The principal architectural finding is a negative one. Under the evaluated Bronze-only regime, the graph-conditioned generator does not establish an advantage over the shuffled-graph control on the prespecified Gate 8 probe. Low attention to the graph soft tokens and the nearly unchanged fusion gate support the narrower interpretation that the seed-42 model made little effective use of that pathway. The result is not evidence that transaction graphs contain no useful information, nor that every possible fusion strategy must fail. It concerns this architecture, training regime, prompt and evaluation procedure. In particular, the serialised facts supplied alongside the graph offer a plausible alternative source for the generated content. The facts-only baseline and the graph-only arm provide complementary evidence, but neither establishes a causal explanation for every individual output. [RESULTS.md §§4.9–4.10]

The strong MLP control further constrains claims about structural contribution. It achieves approximately 0.80 test AUC-PR without message passing, while the primary GATv2 improves on it by approximately 0.070. This margin, rather than the full encoder score, is the relevant comparison when discussing the incremental value of message passing over node-local information. GIN and the graph transformer also outscore GATv2 in the original analysis, and a later replication changes the significance of the transformer comparison. These findings caution against presenting the selected encoder as universally optimal. Encoder classification and narrative faithfulness are distinct tasks; improvement in the former does not itself establish improvement in the latter. [RESULTS.md §§4.5, 4.9]

The H9 results expose a limitation of treating unsupported assertions as the sole measure of narrative safety. Bronze can have perfect measured ZHR while omitting exculpatory information in most narratives. On the full test split, the same omission rate and cases appear across the template and the evaluated learned arms, consistent with the training corpus passing on its own blind spots. A fluent draft can consequently be factually supported in what it says while presenting a one-sided account of a case. H9 is an operationalised omission measure, not proof that every omission changes an investigator's decision; that question requires human evaluation. [RESULTS.md §§4.1–4.2, 4.9]

The measurement instrument also has limits. Method A can miss negated assertions because they do not become claims for checking. The supplementary sweep lowers the seed-42 S1 slice ZHR, but covers only two specific mechanisms and is not a complete correction. Conversely, an audit of substitute-teacher outputs found cue-rule false positives and vocabulary bindings that do not always match ordinary English. The substitute Method B pilot showed weak agreement and difficult claim alignment, so the two methods cannot yet be treated as interchangeable independent validation. These findings qualify both high and low Method A scores, particularly when a system's phrasing differs from Bronze. [RESULTS.md §§4.12–4.12.1]

The preliminary slice is small, ordered by case ID rather than randomly sampled, and evaluated after reduced-data retraining. Its uncertainty and selection limit generalisation, and its values should not be pooled with the full-test results as though only sample size changed. The measured results also come from one synthetic substrate. AMLworld supplies complete simulated ground truth, but its distributions and template narratives do not establish performance on real financial investigations or real SARs. Elliptic2 access has not been requested, and its anonymised, partially labelled Bitcoin subgraphs support a different set of facts. Transfer would require respecting those availability differences rather than filling missing amounts or timestamps. [RESULTS.md §§4.9, 4.11; CLAUDE.md §§2, 9]

Finally, neither Gold reference quality nor investigator decision-making has been validated with recruited human participants. Demographic fairness cannot be inferred from these substrates. Aletheia is therefore a research instrument for draft assistance, not a basis for autonomous filing, account action or a determination of guilt. Human review is necessary but cannot be presumed sufficient to detect omissions, particularly when the omitted evidence is not visible to the reviewer. [CLAUDE.md §9; docs/ETHICS.md §§1–4]

## 6. Conclusion

Aletheia investigates the generation and evaluation of suspicious-activity narratives from transaction subgraphs. Its contribution lies in constructing a paired graph–narrative corpus and a measurement framework, rather than proposing a novel graph-to-language-model fusion architecture. The Bronze corpus supplies deterministic, fact-linked narratives; the bidirectional fact layer supports both construction and checking; and the evaluation separates per-narrative Zero-Hallucination Rate from exculpatory omission. Independent calibration is essential because verifying claims derived from an erroneous record against that same record cannot reveal the original extraction error.

The measurements show why this separation matters. Bronze is faithful by construction under the instrument yet frequently omits exculpatory context. The evaluated learned system does not improve on the template's full-test faithfulness or coverage, and the seed-42 fusion comparison is indistinguishable from its shuffled-graph control on the registered probe. A second completed full-regime seed yields the same Gate 8 verdict, but the missing comparison prevents a completed three-seed conclusion. The strong no-message-passing encoder and the facts-only generator baseline reinforce the need for substantive controls before attributing benefits to graph structure. These are findings about the tested configurations, not a general impossibility result. [RESULTS.md §§4.1–4.2, 4.5, 4.9–4.10]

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
  Attribution-Grounded SAR Generation.* arXiv:2605.18913, 2026
- The Vanguard Group. *Exploring the In-Context Learning Capabilities of LLMs for Money
  Laundering Detection in Financial Graphs.* arXiv:2507.14785, 2025
- *Co-Investigator AI: Agentic AI for AML Compliance Narratives.* arXiv:2509.08380, 2025
- *Regulatory Graphs and GenAI for Real-Time Transaction Monitoring and Compliance
  Explanation in Banking.* arXiv:2506.01093, 2025
- US12469007B2, Actimize Ltd — automatic two-part SAR generation from tabular data
- US12536544B2, Actimize Ltd — automated SAR narrative validation using generative AI

# ICASSP 2027 Author Response

[Submission text](rebuttal_submission.txt) · [Response PDF](rebuttal.pdf) · [中文译稿](RESPONSE_CN.md) · [Supplementary Materials](README.md)

The submission text contains 368 whitespace-delimited words, including reviewer headings and the URL (395 under the hyphen-split check). Use the plain-text file for the submission form; this page adds display formatting.

## Reviewer 7D29
Thank you for requesting clarification. Our compressed presentation may have led to a misunderstanding of the definitions and contribution. Our shared service-entry boundary aligns task continuation, auxiliary continuation, and drift sampling while preserving the asynchronous mission (Secs. 2.1–2.3).

Section 2.1 already defines observations, segments, entry flags, and replay conventions. Immediately before Eq. (2), it defines post-motion distances, power (W), velocity (m/s), workspace violations, overflowing-buffer counts, and separation penalties.

*Supplement S1* lists symbols and units and explains every coefficient as a fixed task weight, threshold, or normalization. For example, the 100 m normalization gives the cost lower-bound coefficient $10^{-4}$. The 15 m velocity gate and 12 m proximity scale serve distinct terms; neither is the 6 m service radius. These choices remain fixed across comparisons. *Supplement S2 and S3.2–S3.3* give full derivations of the reference-reset relation, return identity, and conditional bound; the first two do not depend on reward weights. The four-page technical limit required this compressed presentation.

## Reviewer 460F
We appreciate your account of event semantics and scope. *Supplement S4.1* proves $I-C=U\le2$ for initiated, completed, and unfinished services in this two-AUV model; *S3.2–S3.3* establish the conditional bound under explicit assumptions. Across five seeds and 20 paired scenarios per seed, timer-completed services average 22.70 versus 19.31/18.44 for Entry-LAC/Entry-SAC, with completed-payload gains of 2.14/2.77 Mb. All four paired 95% intervals exclude zero (*S6.1*). Completion follows simulator upload timers, independently of entry credit.

## Reviewer 70C6
Thank you. Section 2.2 uses standard terminal masking for motion segments; the shared boundary also governs auxiliary targets and drift samples. A mission SMDP instead includes upload rewards, elapsed duration, and post-reassignment continuation (*Supplement S2.2–S2.3*). The fixed $\kappa_L L$ regularizer remains at $\mu=0$; independent Lyapunov gains remain unresolved (*S3.1, S6.1*). The continuation comparison and reward-compatibility audit are reported in *S6.3–S6.4*; low completion alone does not establish boundary superiority. Completion gains against Entry-LAC/Entry-SAC persist under both tested currents (*S6.1*).

## Reviewer A7EC
Thank you. *Supplement S6.1* reports completed-payload gains and lower residual sensor buffers and overflow versus Entry-LAC/Entry-SAC, with paired intervals excluding zero. Efficiency, balance, and NearSep remain inconclusive. The bound is conditional on critic and drift assumptions, without mission-wide safety guarantees (*S3.2–S3.3*).

## Supplementary Materials
Given the word limit, details and figures appear under Supplementary: https://github.com/2023nirvana/segment-aligned-auv

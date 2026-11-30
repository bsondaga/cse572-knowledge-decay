\# Task 23: OLMo-1B Feasibility Assessment



\## Objective



Assess the feasibility of extending the knowledge decay

experiments to OLMo-1B for cross-model validation.



\## Hardware Environment



\- Operating system: Windows

\- Total RAM: 15.35 GiB

\- Available RAM at assessment: 3.75 GiB

\- Available disk space: 516.94 GiB

\- PyTorch CPU threads: 8

\- CUDA availability: False

\- Python: 3.11.9

\- PyTorch: 2.15.0+cpu

\- Transformers: 4.44.2



\## Compatibility Assessment



The OLMo architecture is available in the installed

Transformers environment. Imports of OlmoConfig and

OlmoForCausalLM completed successfully.



The existing pre\_update\_inference.py pipeline supports

configurable model names, checkpoint revisions, batch

sizes, exact-match evaluation, and confidence scoring.



However, the pipeline explicitly converts model weights

to FP32.



\## Resource Assessment



A nominal one-billion-parameter model requires approximately

3.73 GiB for FP32 weights alone, excluding activations,

temporary allocations, and other runtime overhead.



Only 3.75 GiB of RAM was available during the assessment.

The environment also lacks CUDA acceleration.



Full-model fine-tuning would require substantially more

memory for gradients, optimizer states, and activations.



Available disk space is sufficient and is not the primary

constraint.



\## Decision



\- Architecture compatibility: GO

\- Existing FP32 inference pipeline: NO-GO under current

&#x20; available-memory conditions

\- Full-model fine-tuning: NO-GO on current hardware

\- Reduced-memory inference: Not evaluated

\- Cross-model forgetting evaluation: Deferred



\## Experimental Status



OLMo model weights were not downloaded or loaded.

No OLMo inference or fine-tuning experiments were conducted.



Consequently, no OLMo accuracy, forgetting rate, runtime,

or cross-model comparison metrics are reported.



\## Impact on Downstream Tasks



The cross-model comparison should use available completed

model experiments. OLMo must be explicitly identified as

an unavailable experimental condition rather than assigned

estimated or fabricated results.



\## Future Work



\- Evaluate OLMo using a GPU-enabled environment.

\- Verify the intended model and checkpoint revisions.

\- Benchmark inference using a small PopQA subset.

\- Investigate reduced-precision or quantized inference.

\- Generate model-specific forgetting labels.

\- Compare completed results using compare\_label\_sets.py.



\## Limitations



This assessment is based on observed hardware availability,

software compatibility checks, and theoretical memory

requirements rather than an actual OLMo runtime benchmark.



Available RAM may change after closing other applications.

The decision does not establish that OLMo is universally

infeasible on CPU hardware.


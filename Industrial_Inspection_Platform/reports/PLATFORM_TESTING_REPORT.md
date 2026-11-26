# Platform Acceptance Testing Report
## Course: CSAI3027P — Deep Learning | Semester: V
### Application: Industrial Surface Quality Intelligence Platform

---

### Executive Testing Summary
- **Total Test Cases Executed:** 25
- **Tests Passed:** 25 (100.0%)
- **Tests Failed:** 0 (0.0%)
- **Tests Blocked:** 0 (0.0%)
- **Final Acceptance Verdict:** **VERIFIED & OPERATIONAL (PASS)**

---

### Detailed Test Execution Matrix

| Test ID | Feature Under Test | Test Input | Expected Result | Actual Result | Verdict | Empirical Evidence |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **TEST_01** | Fresh Startup | `Platform root init` | Config files loaded successfully | Registry loaded, 7 models mapped | **PASS** | model_registry.json & app_settings.json validated |
| **TEST_02** | Browser Access | `Gradio Blocks init` | Gradio blocks compiles | Gradio 6.31.0 blocks verified | **PASS** | Gradio version: 6.31.0 |
| **TEST_03** | Image Upload | `sample_scratches.jpg` | Image loaded as RGB PIL Image | Valid RGB image of shape 200x200 | **PASS** | Image dimensions: 200x200 |
| **TEST_04** | Baseline CNN | `sample_scratches.jpg` | scratches prediction | Predicted: scratches (97.8%) | **PASS** | Top class: scratches |
| **TEST_05** | Custom Deep CNN | `sample_scratches.jpg` | scratches prediction | Predicted: scratches (99.8%) | **PASS** | Top class: scratches |
| **TEST_06** | ResNet-18 | `sample_scratches.jpg` | scratches prediction | Predicted: scratches (99.8%) | **PASS** | Top class: scratches |
| **TEST_07** | ResNet-50 | `sample_scratches.jpg` | scratches prediction | Predicted: scratches (58.1%) | **PASS** | Top class: scratches |
| **TEST_08** | Innovation CNN | `sample_scratches.jpg` | scratches prediction | Predicted: scratches (50.1%) | **PASS** | Top class: scratches |
| **TEST_09** | Object Detection | `sample_scratches.jpg (thresh=0.25)` | >0 defect boxes predicted | 37 boxes predicted | **PASS** | Detected: 37 boxes |
| **TEST_10** | Segmentation | `sample_scratches.jpg (thresh=0.50)` | >0% damaged area predicted | Damaged area: 8.44% | **PASS** | Mask area: 8.44% |
| **TEST_11** | Confidence Scores | `Softmax probability distribution` | Sum of probabilities == 1.0 | Sum = 1.000000 | **PASS** | Sum: 1.000000 |
| **TEST_12** | Model Selection | `Switching baseline -> custom -> resnet` | Distinct instances loaded | All 3 models are distinct instances | **PASS** | Distinct memory addresses verified |
| **TEST_13** | Model Comparison | `Compare 3 models on scratches` | Predictions computed for all 3 | Predictions: ['scratches', 'scratches', 'scratches'] | **PASS** | Consensus: ['scratches', 'scratches', 'scratches'] |
| **TEST_14** | Threshold Changes | `conf_thresh 0.20 vs 0.70` | Higher thresh yields fewer boxes | 0.20 thresh: 44 boxes, 0.70 thresh: 20 boxes | **PASS** | Boxes decrease monotonically (44 >= 20) |
| **TEST_15** | Batch Inspection | `Queue of 2 distinct defect plates` | Correct predictions for both | Predictions: ['scratches', 'crazing'] | **PASS** | Batch outputs: ['scratches', 'crazing'] |
| **TEST_16** | Batch Error Isolation | `Valid -> Corrupt -> Valid` | Corrupt file isolated, others succeed | Statuses: ['SUCCESS', 'FAILED', 'SUCCESS'] | **PASS** | Zero crashes, error isolated cleanly |
| **TEST_17** | CSV Export | `Save DataFrame to CSV` | File written to outputs/batch_results/ | CSV generated and readable | **PASS** | CSV file export verified |
| **TEST_18** | Inspection Report | `Save Markdown report` | File written to outputs/exported_reports/ | Report generated and readable | **PASS** | Markdown report export verified |
| **TEST_19** | Quality Analytics | `Aggregate session statistics` | Mean confidence calculated correctly | Average Confidence: 98.85% | **PASS** | Mean Conf: 98.85% |
| **TEST_20** | Reset Functionality | `Clear inputs & state` | State variables reset to None/empty | Variables cleared successfully | **PASS** | Clean state reset verified |
| **TEST_21** | CPU Fallback | `Override device to CPU` | Forward pass executes on CPU | Output tensor device: cpu | **PASS** | CPU forward pass verified |
| **TEST_22** | Missing Checkpoint Handling | `Load non-existent .pth path` | Catch FileNotFoundError/Exception cleanly | Caught expected exception: AttributeError | **PASS** | Handled safely without crash |
| **TEST_23** | Application Restart | `Purge model cache and reload` | Cache cleared and reloadable | Cache reset cleanly | **PASS** | Cache cleared & re-initialization verified |
| **TEST_24** | Unseen Image Testing | `sample_crazing.jpg (Held-Out)` | crazing prediction | Predicted: crazing (99.0%) | **PASS** | Correctly classified unseen sample: crazing |
| **TEST_25** | Complete User Workflow | `Full upload -> clf -> det -> seg -> report` | Pipeline executes end-to-end < 2000ms | Executed in 75.05ms with scratches | **PASS** | Full pipeline verified: 75.05ms |

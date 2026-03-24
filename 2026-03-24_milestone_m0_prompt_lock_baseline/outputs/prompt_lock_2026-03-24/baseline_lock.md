# M0 Prompt Lock + Baseline Freeze

## Locked prompt
- `PROMPT_SUFFIX_SHA256`: `b8472b4bfcff9b009aca33160df42e5d5f4b6289a7034e6b1bb3eb4b4b82204f`
- `run_qwen3_infer.py` SHA256: `b01c7458ee1987f7189c8499b9938fb78e4a50dd86595a70c296af2593c9752c`
- infer script: `/home/sunlx24/dir_dev/hull/dev/MultimodalOCR/OCRBench_v2/infer_qwen3/run_qwen3_infer.py`
- baseline eval: `/home/sunlx24/dir_dev/hull/dev/MultimodalOCR/OCRBench_v2/res_folder/qwen3_vl_8b_instruct.json`
- baseline rescored: `/home/sunlx24/dir_dev/hull/dev/MultimodalOCR/OCRBench_v2/res_folder/qwen3_vl_8b_instruct_rescored.json`

```text


Only provide the final answer that best matches the benchmark's required format. Do not add any explanation.
```

## Baseline overall
- raw english overall: `0.646`
- raw chinese overall: `0.601`
- rescored english overall: `0.576`
- rescored chinese overall: `0.567`

## Weakest rescored task types
- `chart parsing en` → `0.269` (bucket=`element_parsing`, count=`400`)
- `full-page OCR cn` → `0.297` (bucket=`text_recognition`, count=`200`)
- `math QA en` → `0.320` (bucket=`mathematical_calculation`, count=`300`)
- `text counting en` → `0.330` (bucket=`mathematical_calculation`, count=`200`)
- `table parsing en` → `0.374` (bucket=`element_parsing`, count=`400`)
- `full-page OCR en` → `0.388` (bucket=`text_recognition`, count=`200`)
- `document parsing en` → `0.399` (bucket=`element_parsing`, count=`400`)
- `formula recognition en` → `0.406` (bucket=`element_parsing`, count=`400`)
- `table parsing cn` → `0.417` (bucket=`element_parsing`, count=`300`)
- `document parsing cn` → `0.442` (bucket=`element_parsing`, count=`300`)
- `text spotting en` → `0.487` (bucket=`text_spotting`, count=`200`)
- `text grounding en` → `0.507` (bucket=`text_detection`, count=`200`)

## 200-sample prompt spot-check manifest
- total samples: `200`
- english bucket counts: `{'knowledge_reasoning': 15, 'relationship_extraction': 15, 'text_detection': 15, 'element_parsing': 15, 'visual_text_understanding': 15, 'mathematical_calculation': 15, 'text_recognition': 15, 'text_spotting': 15}`
- chinese bucket counts: `{'relationship_extraction': 16, 'visual_text_understanding': 16, 'element_parsing': 16, 'text_recognition': 16, 'knowledge_reasoning': 16}`

## Gate
- if the current prompt hash stays identical, reuse the existing 10k baseline directly
- only run the 200-sample spot-check after a prompt change

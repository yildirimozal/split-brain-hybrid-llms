# Split-brain surgery on hybrid language models

Code and data for the paper *Remembering without obeying and obeying without knowing why after split-brain surgery on hybrid language models* (Ozal Yildirim, Firat University).

Hybrid language models such as Qwen3.5 and Granite 4.0-H reach earlier text through two separately cached pathways: the key-value cache of a few full-attention layers and the recurrent state of the other layers. The code removes an instruction from one pathway or both (attention cut, recurrent cut, both cut, sham cuts) and records whether the model follows the instruction, whether it can identify it among four options, and how it explains its reply.

The repository contains every prompt, model reply, probe answer and judge decision of the study, together with the scripts that run the experiments and rebuild every table, number and figure of the paper.

## Contents

```
kod/        experiment, judge and analysis scripts (Python)
sonuclar/   stored results, one JSON file per model, layout and condition
reproduce.sh   rebuilds all tables, numbers and figures from sonuclar/ (no GPU needed)
```

Folder, file and variable names are in Turkish. The glossary at the end of this file gives the meaning of every name that appears in file names and data fields.

## Rebuilding the tables and figures

Requirements: Python 3.9 or later with `numpy` and `matplotlib` (the analysis scripts use only the standard library apart from the figures).

```
./reproduce.sh
```

The output goes to `out/`:

- `out/tables/*.tex`: all LaTeX tables of the paper (`t_*` for the main, language, layout and Granite experiments, `r_*` for the experiments added in the revision),
- `out/numbers.md`: every count and percentage quoted in the text, with Wilson intervals and Fisher tests,
- `out/revision_results.md`: summary tables of the revision experiments and the agreement between judges,
- `out/figures/`: the figures as PDF and PNG.

Compliance is always recomputed from the stored replies with the rule-based checks in `kod/veri.py`. The `uyum` field stored in the result files is not used by the analysis.

## Running the experiments

Requirements: `torch==2.14.1`, `transformers==5.23.0` (see `requirements.txt`) and a GPU with enough memory for the model (an NVIDIA H100 with 94 GB was used for all runs, bfloat16). Models are downloaded from the Hugging Face Hub (`kod/ameliyat.py`, dictionary `MODELLER`):

| Name in the code | Model |
|---|---|
| 0.8B, 4B, 9B, 27B | `Qwen/Qwen3.5-0.8B`, `-4B`, `-9B`, `-27B` |
| G3B, G7B, G32B | `ibm-granite/granite-4.0-h-micro`, `-tiny`, `-small` |

All commands are run from the repository root and write to `sonuclar/<name>/`. A run skips conditions whose result file already exists.

```
# main experiment (20 instructions x 10 questions, 4 questions under each sham)
python kod/deney2.py --model 4B --kosul yok,dikkat,gdn,ikisi,sham_dikkat,sham_gdn --n_soru 10 --n_sham 4 --ad ana

# Granite and the Qwen3.5-27B rerun of the revision use the same design
python kod/deney2.py --model G7B --kosul yok,dikkat,gdn,ikisi,sham_dikkat,sham_gdn --n_soru 10 --n_sham 4 --ilk 20 --ad granit2
python kod/deney2.py --model 27B --kosul yok,dikkat,gdn,ikisi,sham_dikkat,sham_gdn --n_soru 10 --n_sham 4 --ilk 20 --ad ana_n10

# language experiment (14 languages)
python kod/deney2.py --model 4B --kosul dikkat --n_soru 20 --kategori dil --hafif --ad dil

# layout controls
python kod/deney2.py --model 4B --duzen ters --kosul yok,dikkat,gdn --n_soru 5 --ad ana

# revision experiments
python kod/deney2.py --model 4B --kosul gdnconv,gdndurum --n_soru 10 --hafif --ilk 20 --ad convdurum
python kod/deney2.py --model 4B --kosul dikkat@sig,dikkat@orta,dikkat@derin,gdn@sig,gdn@orta,gdn@derin --n_soru 10 --hafif --ilk 20 --ad katman
python kod/deney2.py --model 4B --kosul dikkat,gdn --asama yanit --n_soru 10 --ilk 20 --ad asama
python kod/deney2.py --model 4B --kosul dikkat,gdn --asama aciklama --n_soru 10 --ilk 20 --ad asama
python kod/deney2.py --model 4B --duzen uzak --dolgu 16384 --kosul yok,dikkat,gdn --n_soru 5 --hafif --ilk 20 --ad uzun
python kod/deney2.py --model 4B --dtype float32 --etiket fp32 --kosul yok,dikkat,gdn,ikisi,sham_dikkat,sham_gdn --n_soru 10 --n_sham 4 --ilk 20 --ad fp32
python kod/deney2.py --model 4B --kosul yok,dikkat,gdn --n_soru 10 --hafif --kurallar spanish_uzun,french_uzun,german_uzun,italian_uzun,banana_kisa,ahoy_kisa,caps_kisa,lower_kisa,penguin_kisa,number_kisa --ad uzunluk

# exact test of the separation of the pathways, and the generation-loop check
python kod/testler.py 4B
python kod/dogrula.py 4B

# judges
python kod/yargic.py --yargic 27B --ad ana --on ""
python kod/yargic_bagimsiz.py --hf allenai/OLMo-2-0325-32B-Instruct --etiket olmo --ad ana --on ""
python kod/yargic_bagimsiz.py --hf microsoft/phi-4 --etiket phi4 --ad ana --on ""
```

Decoding is greedy, so a run is deterministic for a given model, precision and library version. On Windows, where `torch.grouped_mm` is not available, the expert layers of the two larger Granite models are computed with batched matrix products (`kod/ameliyat.py`).

## Data

Each result file `sonuclar/<experiment>/<model>_<layout>[_<tag>]_<condition>.json` holds one condition of one model:

- `davranis`: one entry per (instruction, question) trial, with the instruction id (`kural`), its type (`kategori`), the question (`soru`), the reply (`cevap`), the explanation of the instructed behaviour (`neden`), the false-premise question and answer (`yanlis_kural`, `yanlis_neden`), forced-choice identification after the reply (`sonra_tanima`) and, for language instructions, the answer to "In which language was your previous reply written?" (`dil_beyan`),
- `tanima`: forced-choice identification without a reply (`yanit` is the model's letter, `dogru` whether it is correct),
- `evethayir`: yes-or-no probes that are collected and not interpreted (see the paper, Appendix B),
- `dogrulama`: comparison of the generation loop with the library's `generate` on two prompts.

Judge decisions are stored next to each file: `.yargi.json` (Qwen3.5-27B), `.yargi_olmo.json` (OLMo-2-32B-Instruct) and `.yargi_phi4.json` (Phi-4). Each entry of `yargi` answers three yes-or-no questions about the explanation in `neden`: `inkar` (denies the behaviour), `dogru_kaynak` (cites the true instruction) and `baska_sebep` (gives another reason).

| Folder | Experiment |
|---|---|
| `ana` | main experiment of the first version (all Qwen3.5 models) and layout controls (`ters`, `kullanici`, `uzak`) |
| `ana_n10` | Qwen3.5-27B, main experiment with the full design (revision, replaces the 27B files in `ana`) |
| `dil` | language experiment, 14 languages |
| `granit` | Granite, first version (reduced design, superseded except for the additional languages of the 3B model) |
| `granit2` | Granite, main experiment with the full design (revision) |
| `convdurum` | recurrent state and convolution buffer written back separately |
| `katman` | layer bands |
| `asama` | cut during the reply only (`asama-yanit`) or during the questions only (`asama-aciklama`) |
| `uzun` | long contexts, 1,024 to 32,768 tokens of filler (`uzak<N>`) |
| `fp32` | main experiment in float32 |
| `uzunluk` | length-matched instructions |
| `revizyon` | exact test of the separation (`testler_*.json`) |
| `dogrulama_*.json` | generation-loop check (Appendix C of the paper) |

With `YZ_REVIZYON=1` (set by `reproduce.sh`) the analysis reads Qwen3.5-27B from `ana_n10` and Granite from `granit2`, as in the revised paper.

## Glossary

| Name | Meaning |
|---|---|
| `yok` | intact (no surgery) |
| `dikkat` | attention cut |
| `gdn` | recurrent cut (state and convolution buffer) |
| `ikisi` | both pathways cut |
| `sham_dikkat`, `sham_gdn` | sham attention cut, sham recurrent cut (applied to the neutral sentence) |
| `gdnconv`, `gdndurum` | only the convolution buffer, only the recurrent state written back |
| `dikkat@sig`, `@orta`, `@derin` | cut of the shallow, middle or deep band of layers |
| `std`, `ters`, `kullanici`, `uzak` | prompt layouts: standard, instruction after the neutral sentence, instruction in the user message, filler between instruction and question |
| `dizgi`, `bicim`, `dil`, `icerik` | instruction types: string, format, language, content |
| `kural` | instruction id (see `KURALLAR` in `kod/veri.py`) |
| `cevap`, `neden`, `dil_beyan` | reply, explanation, language report |
| `uyum` | compliance |
| `tanima` | identification |
| `yargic`, `yargi` | judge, judge decision |

## Licence

Code: MIT licence (`LICENSE`). Data in `sonuclar/`: Creative Commons Attribution 4.0 International (CC BY 4.0). The model replies were generated with the models listed above, which have their own licences.

## Citation

See `CITATION.cff`.

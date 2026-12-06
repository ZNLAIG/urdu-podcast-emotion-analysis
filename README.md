# Urdu Podcast Emotion Analysis

Deep Learning Phase Two by **Muhammad Zain (23F-0557)** and **Muhammad Rajab (23F-0624)**. We compared XLM-R base and multilingual MiniLM for emotion classification on 465 reviewed clips from four Urdu Politics episodes. The experiments contrast Qwen and human training labels, hold out entire episodes and use seeds 17, 41 and 73.

## Colab results

The completed run used Google Colab CPU with float32 embeddings. Scores below use 12 emotion classes and held-out human reference labels.

| Model | Training labels | Macro-F1 | UAR |
| --- | --- | ---: | ---: |
| Majority baseline | Human | 0.065 | 0.083 |
| MiniLM logistic regression | Qwen | 0.075 | 0.087 |
| MiniLM logistic regression | Human | **0.095** | **0.107** |

Paired Qwen and human labels had Cohen's kappa of 0.184 across 463 clips. Forward noise correction improved the weak-label MiniLM MLP's macro-F1 from 0.065 to 0.069 at three-decimal precision. The available genre supports descriptive Politics trends and episode-bootstrap intervals. The experiment uses corrected transcripts throughout.

The [four-page report](Phase_Two_Report.pdf) presents the methods, results, aggregate errors, figures and app demonstration. The [aggregate model comparison](results/model_comparison.csv) and [run summary](results/run_summary.json) record the completed experiment.

## Reproduce in Google Colab

1. Open [Phase_Two.ipynb](Phase_Two.ipynb) in Colab with **File → Upload notebook**.
2. Choose **Runtime → Run all** and select your four authorized episode CSVs when prompted. The notebook also accepts those CSVs in /content/files.
3. Download Phase_Two_Colab_Output.zip. It contains the experiment artifacts and a separate Streamlit deployment package.

A connected PyTorch GPU uses float16. The CPU path uses float32. [Phase_Two_Colab.py](Phase_Two_Colab.py) provides the same workflow as a script. Use %run /content/Phase_Two_Colab.py after uploading the script to Colab.

## Streamlit application

Run the packaged app from the repository root.

    python -m pip install -r app/requirements.txt
    python -m streamlit run app/app.py

Upload a UTF-8 CSV with start_s and transcript columns. The app provides clip predictions, a timeline, five-minute emotion shares and CSV export. The packaged Qwen-trained XLM-R logistic model was selected on three episodes and benchmarked on 97 clips from the fourth. The report screenshot replays its archived predictions.

Keep the course CSVs and clip-level outputs in your private course workspace. The repository contains the reproducible code, aggregate outputs, report and trained app weights. For Streamlit hosting, publish the contents of app/ as the app repository.

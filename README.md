# YouTube engagement and comment classification

**Mher Babasyan** · [Armenian guide](README_HY.md) · [Notebook](YouTube_Midterm_HY.ipynb) · [Presentation](YouTube_Defense_HY.pdf)

Can comments reveal the topic of a channel the model has never seen? Words alone reached **92.23% macro F1**. Adding emoji reduced the score to 84.66%.

![Streamlit dashboard](docs/overview.png)

## Findings and limitations

The December 2026 YouTube Data API snapshot covers 2,500 videos from 50 channels. The [fixed split](results/fixed_split.csv) keeps creators separate across training and testing.

For 786 videos, the project stores word and emoji counts from comments. The [topic models](results/topic_metrics.csv) distinguish comedy, cooking, football, gaming and music. Macro F1 gives each topic equal weight.

The separate engagement experiment models likes per view. Random Subspace reached 85.51% binary accuracy, yet identified only 1.94% of negative examples at the 0.5 threshold. Balanced accuracy was 50.97%. See the [leaderboard](results/leaderboard.csv) and [threshold experiment](results/threshold_experiment.csv).

These results describe one snapshot. Comment features only become available after publication. Performance on future videos and other topics remains untested.

## Explore the dashboard

Use Python 3.12 in a fresh virtual environment. The Armenian dashboard reads saved predictions without an API key.

~~~sh
python -m pip install -r requirements-web.txt
python -m streamlit run app.py
~~~

![Model comparison](docs/models.png)

## Verify the analysis

Recompute metrics from stored predictions and check for overlapping channels.

~~~sh
python -m pip install numpy pandas scikit-learn
python verify_results.py
~~~

For full training, install requirements.txt with pip in a fresh environment. Open the notebook in Jupyter or VS Code, select that kernel and run all cells with REFRESH=False.

For a new snapshot, set YOUTUBE_API_KEY locally and enable REFRESH=True. This consumes API quota and can change the results.

# World Cup 2026 | Poisson Football Analytics

A football analytics project built with Python to estimate expected goals (λ), match outcome probabilities, and the most likely scorelines using historical international football results and independent Poisson distributions.

The project retrospectively analyzes the seven decisive matches of the 2026 FIFA World Cup: four quarter-finals, two semi-finals, and the final.

> **Retrospective analysis:** The 2026 FIFA World Cup concluded on July 19, 2026. This project reconstructs the estimates the model could have generated before each match, using only historical international results available before that match date. These are not presented as forecasts published before the tournament.

## Business Question

How accurately can a Poisson-based statistical model estimate expected goals and match outcome probabilities for major international football matches?

## Technologies

- Python 3.10+
- Pandas — Data manipulation and preprocessing
- NumPy — Numerical calculations
- SciPy — Poisson probability distributions
- Scikit-learn — Model evaluation and confusion matrix
- Matplotlib / Seaborn — Planned data visualization
- Git and GitHub — Version control

## Project Structure

```text
world-cup-2026-poisson-analytics/
│
├── data/
│   ├── international_results.csv
│   └── world_cup_2026_knockout.csv
│
├── outputs/
│   ├── knockout_predictions.csv
│   ├── probability_matrix.csv
│   ├── top_scorelines.csv
│   ├── model_evaluation.csv
│   └── confusion_matrix.csv
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

The historical dataset is downloaded automatically when the program runs for the first time. Generated output files are created locally.

## Data Sources

### Historical International Results

Source: Mart Jürisoo — International Football Results.

- Historical men's international football results.
- Includes match dates, teams, scores, tournament information, and neutral venue indicators.
- Dataset license: CC0 1.0.

Repository: https://github.com/martj42/international_results

### FIFA World Cup 2026 Results

The project uses seven knockout-stage matches, covering the quarter-finals, semi-finals, and final.

Source: FIFA official tournament results.

https://www.fifa.com/en/tournaments/mens/worldcup/2026/articles/knockout-stage-match-schedule-bracket

## Methodology

### 1. Historical Data Processing

The model loads historical international football results and performs basic data cleaning, including date conversion and missing-value removal.

### 2. Temporal Filtering

For every fixture, only historical matches played strictly before the fixture date are considered.

This prevents future information from influencing historical estimates.

### 3. Time-Weighted Team Statistics

Team performance is calculated using international matches from the previous four years.

An exponential decay function gives more importance to recent matches.

The model uses a two-year half-life, meaning that a match from two years ago receives approximately half the weight of a recent match.

### 4. Attack and Defence Ratings

The model estimates each team's offensive and defensive performance relative to the international goal baseline.

A smoothing mechanism (`PRIOR_MATCHES = 8`) reduces extreme estimates when historical samples are limited.

### 5. Expected Goals (λ)

Expected goals are calculated by combining:

- International average goals.
- Team attacking strength.
- Opponent defensive vulnerability.

Simplified formula:

`λ = International Goal Baseline × Team Attack Strength × Opponent Defensive Weakness`

Neutral-site matches are preferred when calculating the international baseline, provided sufficient observations are available.

### 6. Poisson Probability Distribution

Independent Poisson distributions are used to estimate the probability of each team scoring between 0 and 9 goals, plus a 10+ goals category.

The resulting probability matrix allows the model to calculate:

- Home team win probability.
- Draw probability.
- Away team win probability.
- Most likely exact score.
- Top five most probable scorelines.

### 7. Model Evaluation

The model compares expected goals against actual match scores using:

| Metric | Purpose |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| Accuracy | Match outcome classification accuracy |
| Log Loss | Quality of predicted outcome probabilities |
| Brier Score | Multiclass probability accuracy |
| Confusion Matrix | Actual versus predicted match outcomes |

## Model Configuration

The main parameters are defined in `main.py`:

| Parameter | Value | Description |
|---|---:|---|
| Historical window | 4 years | Matches considered for team statistics |
| Half-life | 2 years | Temporal weighting |
| Prior matches | 8 | Statistical smoothing |
| Maximum goals | 10+ | Last probability category |

## Results

After execution, the model generates five CSV files inside the `outputs/` directory.

| File | Description |
|---|---|
| `knockout_predictions.csv` | Expected goals and match outcome probabilities |
| `probability_matrix.csv` | Probability of each possible scoreline |
| `top_scorelines.csv` | Five most probable scorelines per match |
| `model_evaluation.csv` | Model performance metrics |
| `confusion_matrix.csv` | Classification performance |

## Limitations

- Expected goals (λ) in this project are statistical goal expectations, not shot-based Expected Goals (xG).
- The independent Poisson assumption does not fully capture the dependence between both teams' scoring processes.
- The model does not incorporate injuries, starting lineups, suspensions, player performance, Elo ratings, or tactical information.
- Extra-time goals can affect comparisons between expected goals and recorded scores.
- Penalty shootouts are not modeled as regular goals.
- The evaluation dataset contains only seven matches, which is insufficient to establish general predictive performance.

## Installation and Execution

Requirements: Python 3.10 or higher.

Clone the repository:

```bash
git clone https://github.com/jsescobar2707/world-cup-2026-poisson-analytics.git

cd world-cup-2026-poisson-analytics
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

## Future Improvements

- Historical backtesting with larger datasets.
- Elo ratings integration.
- Dixon-Coles model comparison.
- Interactive dashboard using Streamlit.
- Statistical visualizations using Matplotlib and Seaborn.
- Improved probability calibration.

## Author

**Jordan Escobar**

GitHub: https://github.com/jsescobar2707

## Disclaimer

Educational sports analytics project. The model is designed for statistical analysis and experimentation, not betting recommendations or guaranteed predictions.
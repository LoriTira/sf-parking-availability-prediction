# Predicting Street Parking Availability in San Francisco

> **Analytics Edge — Final Project | MIT**

Finding street parking in San Francisco is a notorious challenge, contributing to traffic congestion and driver frustration. This project builds predictive models that estimate the probability of finding an available parking spot on a specific street block at any given hour.

## Overview

We leveraged the **SFMTA dataset of 200+ million parking meter transactions** (2022–2024), enriched with weather data and event schedules from major Bay Area venues, to predict hourly parking availability across 50 of the city's busiest blocks.

## Methodology

### Data Pipeline

1. **Block Sampling** — Derived street blocks from meter inventory, selected the 50 busiest by transaction volume
2. **Occupancy Reconstruction** — Built a full hourly grid (24/7) for each block and computed minute-level occupancy from raw transactions
3. **External Enrichment** — Merged hourly weather (Open-Meteo) and event schedules from 6 major venues (Chase Center, Oracle Park, Bill Graham Civic Auditorium, Levi's Stadium, Oakland Arena, Shoreline Amphitheatre)

### Feature Engineering

| Category | Features |
|----------|----------|
| **Temporal** | Hour, month, day of week, weekend flag, cyclical encodings (sin/cos) |
| **Historical** | 1h lag, 168h (1-week) lag, rolling 3h mean, 14/7-day average |
| **Spatial** | Euclidean distance from each block to each venue |
| **Weather** | Temperature, precipitation, binary rain indicator |
| **Events** | Active event flags, 1h/2h pre-event lags per venue |
| **Interactions** | Hour x Weekend, Lag x Weekend, Event x Weekend, quadratic terms |

### Models

Five model classes were trained on a 70/30 random split (~160K train / ~69K test observations):

| Model | In-Sample R² | Out-of-Sample R² |
|-------|:---:|:---:|
| **Random Forest** | 0.968 | **0.769** |
| Gradient Boosting | 0.708 | 0.704 |
| Linear Regression | 0.693 | 0.694 |
| Neural Network (PyTorch) | 0.686 | 0.677 |
| LASSO | 0.555 | 0.556 |

**Random Forest** achieved the best generalization. **LASSO** served as an effective feature selector, identifying 8 key predictors used by the neural network.

## Key Findings

- **Temporal and historical features** (weekly lag, rolling averages) were the strongest predictors across all models
- **Event schedules** did not meaningfully improve predictions — likely due to limited venue coverage and distance from sampled blocks
- **Weather** had a small but detectable effect (rain slightly increases availability)
- Tree-based ensembles captured non-linear patterns that linear models missed

## Repository Structure

```
├── Analytics Edge Final Project: Parking Availability Prediction.ipynb
│   └── Main analysis: data processing, EDA, feature engineering, modeling, results
├── data_collection.ipynb
│   └── Web scraping scripts for event data (Chase Center, Oracle Park, etc.)
├── data/
│   ├── busiest_blocks.csv              # 50 selected street blocks
│   ├── combined_events.csv             # Merged event schedules
│   ├── open-meteo-*.csv                # Hourly weather data
│   ├── chase_center_events_*.csv       # Chase Center events
│   ├── giants_home_games_*.csv         # SF Giants schedule
│   ├── *_with_times.csv                # Venue event data with times
│   └── (large files excluded — see Data section below)
├── block_availability_distribution.png # Target variable distribution
├── .gitignore
└── README.md
```

## Data

The primary dataset (**SFMTA Parking Meter Detailed Revenue Transactions**) contains 200M+ rows and is too large for this repository. It can be downloaded from the [SF Open Data Portal](https://data.sfgov.org/).

Small reference datasets (events, weather, block list) are included in `data/`.

## Tech Stack

- **Python** — pandas, numpy, scikit-learn, statsmodels
- **PyTorch** — Neural network with MPS (Apple Silicon) acceleration
- **Data Sources** — SFMTA Open Data, Open-Meteo API, Setlist.fm, venue websites

## Authors

MIT Analytics Edge, Fall 2024

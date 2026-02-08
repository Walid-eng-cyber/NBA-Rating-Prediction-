# NBA Rating Prediction

A machine learning project that predicts player market values and ratings based on historical NBA player data.

## Project Overview

This project analyzes all-time NBA player statistics and builds predictive models to estimate player market values and performance ratings. It includes multiple machine learning models with comprehensive performance comparisons.

## Features

- **Data Analysis**: Processes and analyzes all-time NBA player statistics
- **Predictive Modeling**: Implements multiple machine learning algorithms for rating/value prediction
- **Model Comparison**: Includes visualization and comparative analysis of different models
- **Performance Metrics**: Detailed evaluation of model performance using various metrics

## Project Structure

```
Projekt/
├── all_time_nba_players.csv      # Dataset containing NBA player statistics
├── Market_Value.py                # Main Python script for data processing and modeling
├── model_comparison_bars.png       # Bar chart comparing model performance
├── model_comparison_radar.png      # Radar chart for multi-metric comparison
├── model_comparison_table.png      # Performance table visualization
└── README.md                       # This file
```

## Dependencies

- Python 3.x
- pandas
- scikit-learn
- matplotlib
- numpy

## Dataset

The project uses `all_time_nba_players.csv` which contains statistics for all-time NBA players including performance metrics and other relevant features for prediction.

## Usage

Run the main script to process data and train models:

```bash
python Market_Value.py
```

This will:
1. Load and preprocess the NBA player data
2. Train multiple machine learning models
3. Generate comparative visualizations
4. Output model performance metrics

## Output

The script generates three comparison visualizations:
- **model_comparison_bars.png**: Bar chart showing model performance metrics
- **model_comparison_radar.png**: Radar chart for multi-dimensional comparison
- **model_comparison_table.png**: Detailed performance metrics table

## Author

Walid

## License

This project is open source and available on GitHub.

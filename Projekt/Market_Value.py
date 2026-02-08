"""
NBA Player Overall Rating Prediction
=====================================
Using All-Time NBA Players Dataset (NBA 2K style)

This model predicts a player's overall rating based on:
- Individual skill attributes (shooting, defense, etc.)
- Physical characteristics (height, weight, wingspan)
- Position and archetype
- Badge levels

Dataset: All-Time NBA Players (461 legendary players)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge, Lasso
import warnings
warnings.filterwarnings('ignore')


def load_and_clean_data(filepath):
    """Load NBA dataset and perform initial cleaning."""
    
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    print(f"   Loaded {len(df):,} players")
    
    # Show sample players
    print(f"   Sample players: {', '.join(df['name'].head(5).tolist())}")
    
    # Clean height and weight columns
    df['height_cm'] = pd.to_numeric(df['height_cm'], errors='coerce')
    df['weight_kg'] = pd.to_numeric(df['weight_kg'], errors='coerce')
    df['wingspan_cm'] = pd.to_numeric(df['wingspan_cm'], errors='coerce')
    
    # Fill missing physical stats with median
    df['height_cm'] = df['height_cm'].fillna(df['height_cm'].median())
    df['weight_kg'] = df['weight_kg'].fillna(df['weight_kg'].median())
    df['wingspan_cm'] = df['wingspan_cm'].fillna(df['wingspan_cm'].median())
    
    # Clean years in NBA
    df['years_in_the_nba'] = pd.to_numeric(df['years_in_the_nba'], errors='coerce').fillna(0)
    
    return df




def engineer_features(df):
    """Create advanced features for rating prediction."""
    
    df = df.copy()
    

    
    # Outside Scoring attributes
    outside_scoring_cols = ['close_shot', 'mid_range_shot', 'three_point_shot', 
                            'free_throw', 'shot_iq', 'offensive_consistency']
    
    # Inside Scoring attributes  
    inside_scoring_cols = ['layup', 'standing_dunk', 'driving_dunk', 'post_hook',
                           'post_fade', 'post_control', 'draw_foul', 'hands']
    
    # Athleticism attributes
    athleticism_cols = ['speed', 'agility', 'strength', 'vertical', 
                        'stamina', 'hustle', 'overall_durability']
    
    # Playmaking attributes
    playmaking_cols = ['pass_accuracy', 'ball_handle', 'speed_with_ball',
                       'pass_iq', 'pass_vision']
    
    # Defense attributes
    defense_cols = ['interior_defense', 'perimeter_defense', 'steal', 'block',
                    'help_defense_iq', 'pass_perception', 'defensive_consistency']
    
    # Rebounding attributes
    rebounding_cols = ['offensive_rebound', 'defensive_rebound']
    

    
    all_skill_cols = (outside_scoring_cols + inside_scoring_cols + athleticism_cols + 
                      playmaking_cols + defense_cols + rebounding_cols)
    
    for col in all_skill_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(50)
    
    # Create composite scores
    def safe_mean(row, cols):
        valid_cols = [c for c in cols if c in row.index and pd.notna(row[c])]
        if valid_cols:
            return np.mean([row[c] for c in valid_cols])
        return 50
    
    df['outside_scoring_avg'] = df.apply(lambda x: safe_mean(x, outside_scoring_cols), axis=1)
    df['inside_scoring_avg'] = df.apply(lambda x: safe_mean(x, inside_scoring_cols), axis=1)
    df['athleticism_avg'] = df.apply(lambda x: safe_mean(x, athleticism_cols), axis=1)
    df['playmaking_avg'] = df.apply(lambda x: safe_mean(x, playmaking_cols), axis=1)
    df['defense_avg'] = df.apply(lambda x: safe_mean(x, defense_cols), axis=1)
    df['rebounding_avg'] = df.apply(lambda x: safe_mean(x, rebounding_cols), axis=1)
    
    # Overall skill average
    df['all_skills_avg'] = (df['outside_scoring_avg'] + df['inside_scoring_avg'] + 
                            df['athleticism_avg'] + df['playmaking_avg'] + 
                            df['defense_avg'] + df['rebounding_avg']) / 6
    
  
    
    df['bmi'] = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)
    df['wingspan_height_ratio'] = df['wingspan_cm'] / df['height_cm']
    df['size_score'] = (df['height_cm'] - 170) / 30 * 50 + (df['weight_kg'] - 70) / 50 * 50
    

    
    # Clean position
    df['position_1'] = df['position_1'].fillna('SF')
    
    # Position category
    position_map = {
        'PG': 'Guard', 'SG': 'Guard',
        'SF': 'Forward', 'PF': 'Forward',
        'C': 'Center'
    }
    df['position_category'] = df['position_1'].map(position_map).fillna('Forward')
    
    # Position-specific scoring
    df['is_guard'] = (df['position_1'].isin(['PG', 'SG'])).astype(int)
    df['is_forward'] = (df['position_1'].isin(['SF', 'PF'])).astype(int)
    df['is_center'] = (df['position_1'] == 'C').astype(int)
    

    
    badge_cols = [col for col in df.columns if col.startswith('badge_')]
    
    def count_badges(row, level):
        count = 0
        for col in badge_cols:
            if row[col] == level:
                count += 1
        return count
    
    df['gold_badges'] = df.apply(lambda x: count_badges(x, 'gold'), axis=1)
    df['silver_badges'] = df.apply(lambda x: count_badges(x, 'silver'), axis=1)
    df['bronze_badges'] = df.apply(lambda x: count_badges(x, 'bronze'), axis=1)
    df['total_badges'] = df['gold_badges'] + df['silver_badges'] + df['bronze_badges']
    df['badge_score'] = df['gold_badges'] * 3 + df['silver_badges'] * 2 + df['bronze_badges'] * 1
    

    # Elite shooter (3PT >= 85)
    df['is_elite_shooter'] = (df['three_point_shot'] >= 85).astype(int)
    
    # Elite defender
    df['is_elite_defender'] = ((df['interior_defense'] >= 85) | 
                                (df['perimeter_defense'] >= 85)).astype(int)
    
    # Elite athlete
    df['is_elite_athlete'] = ((df['speed'] >= 85) & (df['vertical'] >= 85)).astype(int)
    
    # Elite playmaker
    df['is_elite_playmaker'] = ((df['pass_accuracy'] >= 85) & 
                                 (df['ball_handle'] >= 85)).astype(int)
    
    # Two-way player
    df['is_two_way'] = ((df['defense_avg'] >= 75) & 
                        ((df['outside_scoring_avg'] >= 75) | 
                         (df['inside_scoring_avg'] >= 75))).astype(int)
    

    
    df['archetype'] = df['archetype'].fillna('Unknown')
    df['is_scoring_archetype'] = df['archetype'].str.contains('Scoring|Shooter', case=False, na=False).astype(int)
    df['is_defensive_archetype'] = df['archetype'].str.contains('Defensive|2-Way', case=False, na=False).astype(int)
    df['is_playmaking_archetype'] = df['archetype'].str.contains('Playmaker|Point', case=False, na=False).astype(int)
    
    return df




def prepare_data(df):
    """Prepare features and target for ML models."""
    
    df = df.copy()
    
    # Remove rows with missing overall rating
    df = df.dropna(subset=['overall'])
    df['overall'] = pd.to_numeric(df['overall'], errors='coerce')
    df = df.dropna(subset=['overall'])
    
    # Encode categorical variables
    le_position = LabelEncoder()
    le_category = LabelEncoder()
    
    df['position_encoded'] = le_position.fit_transform(df['position_1'].astype(str))
    df['category_encoded'] = le_category.fit_transform(df['position_category'].astype(str))
    
    # Select features
    feature_columns = [
        # Physical attributes
        'height_cm', 'weight_kg', 'wingspan_cm', 'bmi', 
        'wingspan_height_ratio', 'size_score',
        
        # Position
        'position_encoded', 'category_encoded',
        'is_guard', 'is_forward', 'is_center',
        
        # Core skill attributes
        'close_shot', 'mid_range_shot', 'three_point_shot', 'free_throw',
        'shot_iq', 'offensive_consistency',
        'layup', 'standing_dunk', 'driving_dunk', 
        'post_hook', 'post_fade', 'post_control', 'draw_foul', 'hands',
        'speed', 'agility', 'strength', 'vertical', 'stamina', 'hustle',
        'pass_accuracy', 'ball_handle', 'speed_with_ball', 'pass_iq', 'pass_vision',
        'interior_defense', 'perimeter_defense', 'steal', 'block',
        'help_defense_iq', 'pass_perception', 'defensive_consistency',
        'offensive_rebound', 'defensive_rebound',
        
        # Composite scores
        'outside_scoring_avg', 'inside_scoring_avg', 'athleticism_avg',
        'playmaking_avg', 'defense_avg', 'rebounding_avg', 'all_skills_avg',
        
        # Badge features
        'gold_badges', 'silver_badges', 'bronze_badges', 'total_badges', 'badge_score',
        
        # Special indicators
        'is_elite_shooter', 'is_elite_defender', 'is_elite_athlete',
        'is_elite_playmaker', 'is_two_way',
        'is_scoring_archetype', 'is_defensive_archetype', 'is_playmaking_archetype',
        
        # Other
        'intangibles', 'potential'
    ]
    
    # Keep only columns that exist
    feature_columns = [c for c in feature_columns if c in df.columns]
    
    # Fill any remaining NaN
    for col in feature_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median() if df[col].dtype in ['float64', 'int64'] else 50)
    
    X = df[feature_columns]
    y = df['overall']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_columns, scaler, df




def train_models(X_train, X_test, y_train, y_test, feature_columns):
    """Train and evaluate multiple regression models."""
    
    models = {
        'Random Forest': RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=3,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            min_samples_split=3,
            random_state=42
        ),
        'Ridge Regression': Ridge(alpha=1.0)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"   Training {name}...")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        
        results[name] = {
            'model': model,
            'predictions': y_pred,
            'actuals': y_test,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'CV_R2_mean': cv_scores.mean(),
            'CV_R2_std': cv_scores.std()
        }
    
    return results


def get_feature_importance(model, feature_columns):
    """Extract feature importance from tree-based models."""
    
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        return importance
    return None



def predict_player_rating(model, scaler, player_data, feature_columns):
    """Predict overall rating for a single player."""
    
    player_df = pd.DataFrame([player_data])
    player_df = engineer_features(player_df)
    
    # Add default encoded values
    player_df['position_encoded'] = 0
    player_df['category_encoded'] = 0
    
    # Ensure all features exist
    for col in feature_columns:
        if col not in player_df.columns:
            player_df[col] = 50 
    
    X = player_df[feature_columns].fillna(50)
    X_scaled = scaler.transform(X)
    
    prediction = model.predict(X_scaled)[0]
    return round(max(60, min(99, prediction)))  


def analyze_player_strengths(player_row):
    """Analyze a player's strengths and weaknesses."""
    
    categories = {
        'Outside Scoring': ['close_shot', 'mid_range_shot', 'three_point_shot', 'free_throw'],
        'Inside Scoring': ['layup', 'standing_dunk', 'driving_dunk', 'post_hook', 'post_fade'],
        'Athleticism': ['speed', 'agility', 'strength', 'vertical', 'stamina'],
        'Playmaking': ['pass_accuracy', 'ball_handle', 'speed_with_ball', 'pass_iq', 'pass_vision'],
        'Defense': ['interior_defense', 'perimeter_defense', 'steal', 'block', 'help_defense_iq'],
        'Rebounding': ['offensive_rebound', 'defensive_rebound']
    }
    
    results = {}
    for category, attrs in categories.items():
        values = [player_row.get(attr, 50) for attr in attrs if attr in player_row]
        if values:
            results[category] = np.mean([v for v in values if pd.notna(v)])
    
    return results




def analyze_by_position(df):
    """Analyze ratings by position."""
    
    position_stats = df.groupby('position_1').agg({
        'overall': ['mean', 'min', 'max', 'count'],
        'outside_scoring_avg': 'mean',
        'inside_scoring_avg': 'mean',
        'athleticism_avg': 'mean',
        'playmaking_avg': 'mean',
        'defense_avg': 'mean'
    }).round(1)
    
    position_stats.columns = ['Avg Rating', 'Min', 'Max', 'Count', 
                              'Outside', 'Inside', 'Athletic', 'Playmaking', 'Defense']
    
    return position_stats.sort_values('Avg Rating', ascending=False)


def find_similar_players(df, player_name, top_n=5):
    """Find players with similar skill profiles."""
    
    skill_cols = ['outside_scoring_avg', 'inside_scoring_avg', 'athleticism_avg',
                  'playmaking_avg', 'defense_avg', 'rebounding_avg']
    
    # Get target player
    target = df[df['name'].str.contains(player_name, case=False, na=False)]
    
    if target.empty:
        return None
    
    target = target.iloc[0]
    target_skills = target[skill_cols].values
    
    # Calculate similarity
    similarities = []
    for idx, row in df.iterrows():
        if row['name'] != target['name']:
            row_skills = row[skill_cols].values
            distance = np.sqrt(np.sum((target_skills - row_skills) ** 2))
            similarities.append({
                'name': row['name'],
                'position': row['position_1'],
                'overall': row['overall'],
                'similarity_score': 100 - distance  # Higher is more similar
            })
    
    return pd.DataFrame(similarities).nlargest(top_n, 'similarity_score')



if __name__ == "__main__":
    
    print("=" * 70)
    print("   NBA PLAYER OVERALL RATING PREDICTION")
    print("   All-Time NBA Players Dataset") 
    print("=" * 70)
    
    # Load data
    print("\nLoading and cleaning data...")
    df = load_and_clean_data('./all_time_nba_players.csv')
    
    # Feature engineering
    print("\n Engineering features")
    df = engineer_features(df)
    print(f"   Created {len([c for c in df.columns if c not in ['name', 'team', 'archetype']])} features")
    
    # Prepare data
    print("\nPreparing data for modeling...")
    X_train, X_test, y_train, y_test, feature_columns, scaler, df_processed = prepare_data(df)
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    print(f"   Features: {len(feature_columns)}")
    
    # Train models
    print("\nTraining models...")
    results = train_models(X_train, X_test, y_train, y_test, feature_columns)
    
    # Results
    print("\n" + "=" * 70)
    print("   MODEL PERFORMANCE COMPARISON")
    print("=" * 70)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        print(f"   MAE:  {metrics['MAE']:.2f} rating points")
        print(f"   RMSE: {metrics['RMSE']:.2f} rating points")
        print(f"   R²:   {metrics['R2']:.4f}")
        print(f"   CV R² (5-fold): {metrics['CV_R2_mean']:.4f} ± {metrics['CV_R2_std']:.4f}")
    
    # Best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['R2'])
    best_model = results[best_model_name]['model']
    print(f"\n Best Model: {best_model_name}")
    
    # Feature importance
    print("\n" + "=" * 70)
    print("TOP 20 MOST IMPORTANT FEATURES")
    print("=" * 70)
    
    importance = get_feature_importance(best_model, feature_columns)
    if importance is not None:
        print("\n" + importance.head(20).to_string(index=False))
    
    # Position analysis
    print("\n" + "=" * 70)
    print("   RATINGS BY POSITION")
    print("=" * 70)
    
    position_stats = analyze_by_position(df_processed)
    print("\n" + position_stats.to_string())
    
    # Sample predictions
    print("\n" + "=" * 70)
    print("   SAMPLE PREDICTIONS - LEGENDARY PLAYERS")
    print("=" * 70)
    
    legendary_players = ['Michael Jordan', 'LeBron James', 'Kobe Bryant', 'Shaquille O\'Neal',
                         'Stephen Curry', 'Kevin Durant', 'Magic Johnson', 'Larry Bird',
                         'Tim Duncan', 'Kareem Abdul-Jabbar']
    
    for player_name in legendary_players:
        player_row = df_processed[df_processed['name'].str.contains(player_name, case=False, na=False)]
        
        if not player_row.empty:
            player_row = player_row.iloc[0]
            actual = player_row['overall']
            predicted = predict_player_rating(best_model, scaler, player_row.to_dict(), feature_columns)
            error = predicted - actual
            
            print(f"\n{player_row['name']} ({player_row['position_1']}):")
            print(f"   Actual:    {actual:.0f}")
            print(f"   Predicted: {predicted}")
            print(f"   Error:     {error:+.0f}")
    
    # Top rated players
    print("\n" + "=" * 70)
    print("   TOP 15 HIGHEST RATED PLAYERS")
    print("=" * 70)
    
    top_players = df_processed.nlargest(15, 'overall')[
        ['name', 'position_1', 'overall', 'gold_badges', 'all_skills_avg']
    ]
    print("\n" + top_players.to_string(index=False))
    
    # Player similarity example
    print("\n" + "=" * 70)
    print("   PLAYER SIMILARITY ANALYSIS")
    print("=" * 70)
    
    for search_name in ['LeBron', 'Curry', 'Shaq']:
        similar = find_similar_players(df_processed, search_name, top_n=5)
        if similar is not None:
            target = df_processed[df_processed['name'].str.contains(search_name, case=False, na=False)].iloc[0]
            print(f"\nPlayers most similar to {target['name']}:")
            print(similar.to_string(index=False))
    
    # What makes a 90+ player?
    print("\n" + "=" * 70)
    print("   WHAT MAKES A 90+ OVERALL PLAYER?")
    print("=" * 70)
    
    elite_players = df_processed[df_processed['overall'] >= 90]
    good_players = df_processed[(df_processed['overall'] >= 80) & (df_processed['overall'] < 90)]
    
    print(f"\nComparing {len(elite_players)} elite players (90+) vs {len(good_players)} good players (80-89):")
    
    comparison_cols = ['outside_scoring_avg', 'inside_scoring_avg', 'athleticism_avg',
                       'playmaking_avg', 'defense_avg', 'gold_badges', 'badge_score']
    
    print(f"\n{'Attribute':<25} {'Elite (90+)':<15} {'Good (80-89)':<15} {'Difference':<10}")
    print("-" * 65)
    
    for col in comparison_cols:
        elite_avg = elite_players[col].mean()
        good_avg = good_players[col].mean()
        diff = elite_avg - good_avg
        print(f"{col:<25} {elite_avg:<15.1f} {good_avg:<15.1f} {diff:+.1f}")
    
    # Create custom player prediction
    print("\n" + "=" * 70)
    print("   CUSTOM PLAYER RATING PREDICTION")
    print("=" * 70)
    
    # Example: Create a hypothetical player
    custom_player = {
        'name': 'Custom Player',
        'position_1': 'SG',
        'archetype': 'Sharpshooter',
        'nationality_1': 'United States',
        'height_cm': 196,
        'weight_kg': 93,
        'wingspan_cm': 206,
        'close_shot': 88,
        'mid_range_shot': 90,
        'three_point_shot': 92,
        'free_throw': 85,
        'shot_iq': 88,
        'offensive_consistency': 85,
        'layup': 85,
        'standing_dunk': 60,
        'driving_dunk': 80,
        'post_hook': 50,
        'post_fade': 75,
        'post_control': 55,
        'draw_foul': 80,
        'hands': 82,
        'speed': 88,
        'agility': 86,
        'strength': 70,
        'vertical': 85,
        'stamina': 90,
        'hustle': 88,
        'pass_accuracy': 82,
        'ball_handle': 88,
        'speed_with_ball': 86,
        'pass_iq': 80,
        'pass_vision': 78,
        'interior_defense': 55,
        'perimeter_defense': 85,
        'steal': 82,
        'block': 45,
        'help_defense_iq': 80,
        'pass_perception': 82,
        'defensive_consistency': 82,
        'offensive_rebound': 35,
        'defensive_rebound': 55,
        'intangibles': 90,
        'potential': 95
    }
    
    predicted_rating = predict_player_rating(best_model, scaler, custom_player, feature_columns)
    
    print(f"\nCustom Player Profile (SG - Elite Shooter):")
    print(f"   Three-Point Shot: {custom_player['three_point_shot']}")
    print(f"   Mid-Range Shot: {custom_player['mid_range_shot']}")
    print(f"   Speed: {custom_player['speed']}")
    print(f"   Ball Handle: {custom_player['ball_handle']}")
    print(f"   Perimeter Defense: {custom_player['perimeter_defense']}")
    print(f"\n Predicted Overall Rating: {predicted_rating}")
    
    # Summary
    print("\n" + "=" * 70)
    print("   SUMMARY")
    print("=" * 70)
    print(f"""
    Dataset: {len(df_processed)} All-Time NBA Players
    
    Best Model: {best_model_name}
    - R² Score: {results[best_model_name]['R2']:.4f}
    - MAE: {results[best_model_name]['MAE']:.2f} rating points
    - RMSE: {results[best_model_name]['RMSE']:.2f} rating points
    
    Key Insights:
    - Average Overall Rating: {df_processed['overall'].mean():.1f}
    - Highest Rated: {df_processed.loc[df_processed['overall'].idxmax(), 'name']} ({df_processed['overall'].max():.0f})
    - Most Important Feature: {importance.iloc[0]['feature']}
    
    Model can predict player ratings within ~{results[best_model_name]['MAE']:.1f} points accuracy!
    """)
    
    # ==========================================
    # MODEL COMPARISON VISUALIZATION
    # ==========================================
    
    print("\n" + "=" * 70)
    print("   GENERATING MODEL COMPARISON VISUALIZATIONS...")
    print("=" * 70)
    
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    
    # Prepare data for visualizations
    models = list(results.keys())
    mae_scores = [results[model]['MAE'] for model in models]
    rmse_scores = [results[model]['RMSE'] for model in models]
    r2_scores = [results[model]['R2'] for model in models]
    
    # === FIGURE 1: BAR CHART COMPARISON ===
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Model Performance Comparison', fontsize=18, fontweight='bold', y=1.02)
    
    colors = ['#4A90E2', '#FF6B35', '#50C878', '#FFB84D']
    
    # MAE Subplot
    bars1 = axes[0].bar(models, mae_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('MAE (Lower is Better)', fontsize=12, fontweight='bold')
    axes[0].set_title('Mean Absolute Error', fontsize=13, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0].set_ylim(0, max(mae_scores) * 1.15)
    for bar in bars1:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # RMSE Subplot
    bars2 = axes[1].bar(models, rmse_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('RMSE (Lower is Better)', fontsize=12, fontweight='bold')
    axes[1].set_title('Root Mean Squared Error', fontsize=13, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    axes[1].set_ylim(0, max(rmse_scores) * 1.15)
    for bar in bars2:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # R² Subplot
    bars3 = axes[2].bar(models, r2_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[2].set_ylabel('R² Score (Higher is Better)', fontsize=12, fontweight='bold')
    axes[2].set_title('Coefficient of Determination', fontsize=13, fontweight='bold')
    axes[2].grid(axis='y', alpha=0.3, linestyle='--')
    axes[2].set_ylim(0, 1)
    for bar in bars3:
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_comparison_bars.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: model_comparison_bars.png")
    plt.close()
    
    # === FIGURE 2: RADAR CHART ===
    categories = ['MAE\n(inverted)', 'RMSE\n(inverted)', 'R² Score']
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    for idx, model in enumerate(models):
        values = [
            1 - (mae_scores[idx] / max(mae_scores)),  # Normalized MAE (inverted)
            1 - (rmse_scores[idx] / max(rmse_scores)),  # Normalized RMSE (inverted)
            r2_scores[idx]  # R² already in 0-1 range
        ]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2.5, label=model, color=colors[idx], markersize=8)
        ax.fill(angles, values, alpha=0.15, color=colors[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=12, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=10)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11, framealpha=0.95)
    
    plt.title('Normalized Model Performance Profile', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('model_comparison_radar.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: model_comparison_radar.png")
    plt.close()
    
    # === FIGURE 3: PERFORMANCE SUMMARY TABLE ===
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis('tight')
    ax.axis('off')
    
    # Create table data
    table_data = []
    table_data.append(['Model', 'MAE', 'RMSE', 'R² Score', 'Rank'])
    
    # Sort by R² score to determine ranking
    ranked_models = sorted(models, key=lambda x: results[x]['R2'], reverse=True)
    
    for rank, model in enumerate(ranked_models, 1):
        table_data.append([
            model,
            f"{results[model]['MAE']:.3f}",
            f"{results[model]['RMSE']:.3f}",
            f"{results[model]['R2']:.4f}",
            f"#{rank}"
        ])
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                    colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # Style header row
    for i in range(5):
        cell = table[(0, i)]
        cell.set_facecolor('#2C3E50')
        cell.set_text_props(weight='bold', color='white', fontsize=12)
    
    # Style data rows with alternating colors
    for i in range(1, len(table_data)):
        for j in range(5):
            cell = table[(i, j)]
            if i % 2 == 0:
                cell.set_facecolor('#ECF0F1')
            else:
                cell.set_facecolor('#FFFFFF')
            
            # Highlight best model (Gradient Boosting if rank 1)
            if table_data[i][0] == best_model_name:
                cell.set_facecolor('#FFE5B4')
                cell.set_text_props(weight='bold')
            
            cell.set_edgecolor('#BDC3C7')
            cell.set_linewidth(1.5)
    
    plt.title('Model Performance Summary & Rankings', fontsize=16, fontweight='bold', pad=20)
    plt.savefig('model_comparison_table.png', dpi=300, bbox_inches='tight')
    print("Saved: model_comparison_table.png")
    plt.close()
    
    print("\n✓ All model comparison visualizations completed!")
    print("  Generated files:")
    print(" model_comparison_bars.png")
    print("  model_comparison_radar.png")
    print("  model_comparison_table.png")
# train_model_with_tiers.py
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os
import json

class CollegeTierSystem:
    """Define college tiers based on reputation, location, and quality"""
    
    @staticmethod
    def get_college_tiers():
        """Define college tiers (customize based on your region)"""
        return {
            # Tier 1: Premier Institutes (IITs, NITs, top government colleges)
            'TIER_1': {
                'codes': ['6271', '6006', '6011'],  # Example: COEP, VJTI
                'keywords': ['Indian Institute of Technology', 'IIT', 'NIT', 
                           'Delhi Technological University', 'BITS', 'IIIT'],
                'location_bonus': ['Mumbai', 'Pune', 'Delhi', 'Bangalore', 'Chennai'],
                'base_priority': 100
            },
            
            # Tier 2: Top Government/Autonomous Colleges
            'TIER_2': {
                'keywords': ['Government College of Engineering', 'COE', 'PCCoE', 'D.Y. Patil',
                           'Vishwakarma', 'AISSMS', 'MIT', 'Sinhgad', 'Symbiosis'],
                'location_bonus': ['Pune', 'Mumbai', 'Nagpur'],
                'base_priority': 80
            },
            
            # Tier 3: Good Private/Government Colleges
            'TIER_3': {
                'keywords': ['Engineering College', 'Institute of Technology', 'College of Engineering'],
                'location_bonus': ['Pune', 'Mumbai', 'Ahmednagar', 'Aurangabad'],
                'base_priority': 60
            },
            
            # Tier 4: Other Colleges
            'TIER_4': {
                'keywords': [],
                'base_priority': 40
            }
        }
    
    @staticmethod
    def assign_college_tier(college_name, college_code, location=None):
        """Assign tier to a college based on name and location"""
        tiers = CollegeTierSystem.get_college_tiers()
        college_name = str(college_name).upper()
        
        # Check Tier 1 by code
        if str(college_code) in tiers['TIER_1']['codes']:
            return 'TIER_1', tiers['TIER_1']['base_priority']
        
        # Check by keywords
        for tier_name, tier_info in tiers.items():
            if tier_name == 'TIER_4':  # Default tier
                continue
                
            for keyword in tier_info['keywords']:
                if keyword.upper() in college_name:
                    priority = tier_info['base_priority']
                    
                    # Location bonus
                    if location and 'location_bonus' in tier_info:
                        if any(loc.upper() in str(location).upper() for loc in tier_info['location_bonus']):
                            priority += 10
                    
                    return tier_name, priority
        
        # Default to Tier 4
        return 'TIER_4', tiers['TIER_4']['base_priority']
    
    @staticmethod
    def calculate_adjusted_probability(base_probability, college_tier, student_percentile):
        """
        Adjust probability based on:
        1. College tier (higher tier = more competitive)
        2. Student percentile
        3. Match between student caliber and college tier
        """
        tier_weights = {
            'TIER_1': 1.2,  # Harder to get into
            'TIER_2': 1.0,   # Standard
            'TIER_3': 0.8,   # Easier
            'TIER_4': 0.6    # Much easier
        }
        
        # Base adjustment
        adjusted_prob = base_probability / tier_weights.get(college_tier, 1.0)
        
        # Student percentile adjustment
        if student_percentile >= 99:
            # Top students have better chances at all tiers
            if college_tier == 'TIER_1':
                adjusted_prob = min(adjusted_prob * 1.5, 0.95)
            elif college_tier == 'TIER_2':
                adjusted_prob = min(adjusted_prob * 1.3, 0.98)
        elif student_percentile >= 95:
            # Good students
            if college_tier == 'TIER_1':
                adjusted_prob = adjusted_prob * 0.7
            elif college_tier == 'TIER_2':
                adjusted_prob = min(adjusted_prob * 1.1, 0.90)
        
        # Cap between 0 and 1
        return max(0, min(1, adjusted_prob))

class EnhancedAdmissionPredictor:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.college_tier_map = {}
        self.branch_demand_map = {}
    
    def prepare_data(self, df):
        """Prepare data with college tiers and branch demand"""
        print("Preparing data with college tiers...")
        
        # Create college tier mapping
        print("  Assigning college tiers...")
        self.college_tier_map = {}
        
        for idx, row in df.iterrows():
            college_code = str(row['College_Code'])
            college_name = str(row['College_Name'])
            
            if college_code not in self.college_tier_map:
                tier, priority = CollegeTierSystem.assign_college_tier(college_name, college_code)
                self.college_tier_map[college_code] = {
                    'tier': tier,
                    'priority': priority,
                    'name': college_name
                }
        
        # Calculate branch demand (based on average percentile)
        print("  Calculating branch demand...")
        self.branch_demand_map = {}
        branch_stats = df.groupby('Branch_Name')['Score_Percentile'].agg(['mean', 'count'])
        
        for branch, stats in branch_stats.iterrows():
            demand_level = 'HIGH' if stats['mean'] >= 85 else 'MEDIUM' if stats['mean'] >= 75 else 'LOW'
            self.branch_demand_map[branch] = {
                'demand': demand_level,
                'avg_percentile': stats['mean'],
                'count': stats['count']
            }
        
        # Add features to dataframe
        df = df.copy()
        df['College_Tier'] = df['College_Code'].map(lambda x: self.college_tier_map.get(str(x), {}).get('tier', 'TIER_4'))
        df['College_Priority'] = df['College_Code'].map(lambda x: self.college_tier_map.get(str(x), {}).get('priority', 40))
        df['Branch_Demand'] = df['Branch_Name'].map(lambda x: self.branch_demand_map.get(x, {}).get('demand', 'MEDIUM'))
        
        # Encode categorical variables
        categorical_cols = ['Category', 'Branch_Name', 'College_Tier', 'Branch_Demand']
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        # Create target: admission likelihood considering tier
        # Higher tier colleges are harder to get into even with same percentile
        df['Tier_Adjusted_Score'] = df['Score_Percentile'] * (df['College_Priority'] / 100)
        df['admitted'] = (df['Tier_Adjusted_Score'] >= df['Tier_Adjusted_Score'].quantile(0.7)).astype(int)
        
        print(f"  College tiers assigned: {len(self.college_tier_map)} colleges")
        print(f"  Branch demand levels: {len(self.branch_demand_map)} branches")
        
        return df
    
    def train_model(self, df):
        """Train the enhanced model"""
        # Prepare data
        df_processed = self.prepare_data(df)
        
        # Features for training
        features = [
            'Rank', 
            'Score_Percentile', 
            'Category_encoded',
            'Branch_Name_encoded',
            'College_Tier_encoded',
            'Branch_Demand_encoded',
            'College_Priority'
        ]
        
        # Only use features that exist
        features = [f for f in features if f in df_processed.columns]
        
        X = df_processed[features]
        y = df_processed['admitted']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            verbose=1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"\nModel Performance:")
        print(f"  Training Accuracy: {train_score:.4f}")
        print(f"  Testing Accuracy: {test_score:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nFeature Importance:")
        print(feature_importance)
        
        return self.model
    
    def predict_with_priority(self, student_profile, college_code, branch_name):
        """Predict admission probability with tier adjustment"""
        if self.model is None:
            raise ValueError("Model not trained")
        
        # Get college tier
        college_info = self.college_tier_map.get(str(college_code), {})
        college_tier = college_info.get('tier', 'TIER_4')
        college_priority = college_info.get('priority', 40)
        
        # Get branch demand
        branch_info = self.branch_demand_map.get(branch_name, {})
        branch_demand = branch_info.get('demand', 'MEDIUM')
        
        # Prepare features for base prediction
        features_dict = {
            'Rank': student_profile['rank'],
            'Score_Percentile': student_profile['percentile'],
            'Category_encoded': self.label_encoders['Category'].transform([student_profile['category']])[0],
            'Branch_Name_encoded': self.label_encoders['Branch_Name'].transform([branch_name])[0],
            'College_Tier_encoded': self.label_encoders['College_Tier'].transform([college_tier])[0],
            'Branch_Demand_encoded': self.label_encoders['Branch_Demand'].transform([branch_demand])[0],
            'College_Priority': college_priority
        }
        
        # Create feature array (only existing features)
        existing_features = [f for f in features_dict.keys() if f in self.model.feature_names_in_]
        feature_values = [features_dict[f] for f in existing_features]
        
        # Base prediction
        base_prob = self.model.predict_proba([feature_values])[0][1]
        
        # Apply tier-based adjustment
        adjusted_prob = CollegeTierSystem.calculate_adjusted_probability(
            base_prob, 
            college_tier, 
            student_profile['percentile']
        )
        
        return adjusted_prob, college_tier, college_priority
    
    def get_smart_recommendations(self, student_profile, top_n=15):
        """Get intelligent recommendations considering student caliber and college tiers"""
        recommendations = []
        
        print(f"\nGenerating recommendations for student with {student_profile['percentile']} percentile...")
        
        # Determine student caliber
        if student_profile['percentile'] >= 99:
            student_caliber = 'TOP'
            print("  Student Caliber: TOP (99+ percentile)")
        elif student_profile['percentile'] >= 95:
            student_caliber = 'HIGH'
            print("  Student Caliber: HIGH (95-99 percentile)")
        elif student_profile['percentile'] >= 85:
            student_caliber = 'MEDIUM'
            print("  Student Caliber: MEDIUM (85-95 percentile)")
        else:
            student_caliber = 'LOW'
            print(f"  Student Caliber: LOW (<85 percentile)")
        
        # For each college-branch combination
        for college_code, college_info in self.college_tier_map.items():
            # Get all branches for this college (from training data)
            college_branches = set()
            # In practice, you'd get this from your data
            
            # For now, use common branches
            common_branches = ['Computer Engineering', 'IT', 'Mechanical Engineering', 
                              'Civil Engineering', 'Electrical Engineering']
            
            for branch in common_branches:
                # Check if branch matches preferences
                if student_profile['preferred_branches'] and branch not in student_profile['preferred_branches']:
                    continue
                
                try:
                    # Predict probability
                    prob, tier, priority = self.predict_with_priority(
                        student_profile, college_code, branch
                    )
                    
                    # Apply student-caliber based filtering
                    final_prob = prob
                    
                    # For TOP students, boost chances at top colleges
                    if student_caliber == 'TOP':
                        if tier == 'TIER_1':
                            final_prob = min(prob * 1.3, 0.98)
                        elif tier == 'TIER_2':
                            final_prob = min(prob * 1.5, 0.99)
                    
                    # For HIGH students, realistic chances
                    elif student_caliber == 'HIGH':
                        if tier == 'TIER_1':
                            final_prob = prob * 0.9
                        elif tier == 'TIER_2':
                            final_prob = min(prob * 1.2, 0.95)
                    
                    # Calculate recommendation score (combination of probability and college quality)
                    recommendation_score = (final_prob * 0.6) + (priority / 100 * 0.4)
                    
                    recommendations.append({
                        'college_code': college_code,
                        'college_name': college_info['name'],
                        'branch': branch,
                        'probability': round(final_prob, 3),
                        'tier': tier,
                        'priority_score': priority,
                        'recommendation_score': round(recommendation_score, 3),
                        'category_tag': self._categorize_recommendation(final_prob, tier, student_caliber)
                    })
                    
                except Exception as e:
                    continue
        
        # Sort by recommendation score (not just probability)
        recommendations.sort(key=lambda x: x['recommendation_score'], reverse=True)
        
        # Filter based on student caliber
        filtered_recommendations = []
        for rec in recommendations:
            # For TOP students, focus on Tier 1 & 2
            if student_caliber == 'TOP' and rec['tier'] in ['TIER_1', 'TIER_2']:
                filtered_recommendations.append(rec)
            # For HIGH students, Tier 1-3
            elif student_caliber == 'HIGH' and rec['tier'] in ['TIER_1', 'TIER_2', 'TIER_3']:
                filtered_recommendations.append(rec)
            # For others, all tiers
            else:
                filtered_recommendations.append(rec)
        
        return filtered_recommendations[:top_n]
    
    def _categorize_recommendation(self, probability, tier, student_caliber):
        """Categorize recommendation intelligently"""
        if probability >= 0.8:
            return "Safe Bet"
        elif probability >= 0.6:
            return "Good Match"
        elif probability >= 0.4:
            if tier in ['TIER_1', 'TIER_2'] and student_caliber in ['TOP', 'HIGH']:
                return "Worth Applying"
            else:
                return "Reachable"
        elif probability >= 0.2:
            return "Ambitious"
        else:
            return "Long Shot"
    
    def save_model(self, path='enhanced_predictor.joblib'):
        """Save the enhanced model"""
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'college_tier_map': self.college_tier_map,
            'branch_demand_map': self.branch_demand_map
        }
        joblib.dump(model_data, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path='enhanced_predictor.joblib'):
        """Load the enhanced model"""
        model_data = joblib.load(path)
        self.model = model_data['model']
        self.label_encoders = model_data['label_encoders']
        self.college_tier_map = model_data['college_tier_map']
        self.branch_demand_map = model_data['branch_demand_map']
        print(f"Model loaded from {path}")

# Main training script
def main():
    print("="*70)
    print("ENHANCED COLLEGE ADMISSION PREDICTOR WITH TIER SYSTEM")
    print("="*70)
    
    # Load your data
    try:
        df = pd.read_csv('college_data.csv')
        print(f"Loaded {len(df)} records")
    except FileNotFoundError:
        print("Error: college_data.csv not found!")
        print("Please ensure the CSV file is in the same directory.")
        return
    
    # Initialize and train enhanced predictor
    predictor = EnhancedAdmissionPredictor()
    predictor.train_model(df)
    
    # Save model
    predictor.save_model('enhanced_college_predictor.joblib')
    
    # Test with different student profiles
    print("\n" + "="*70)
    print("TESTING RECOMMENDATIONS")
    print("="*70)
    
    test_profiles = [
        {
            'name': 'TOP Student (99.5 percentile)',
            'percentile': 99.5,
            'rank': 1000,
            'category': 'GOPENS',
            'preferred_branches': ['Computer Engineering', 'IT']
        },
        {
            'name': 'GOOD Student (96.0 percentile)',
            'percentile': 96.0,
            'rank': 5000,
            'category': 'GOBCS',
            'preferred_branches': ['Computer Engineering', 'Mechanical Engineering']
        },
        {
            'name': 'AVERAGE Student (85.0 percentile)',
            'percentile': 85.0,
            'rank': 25000,
            'category': 'GSCS',
            'preferred_branches': ['Civil Engineering', 'Electrical Engineering']
        }
    ]
    
    for profile in test_profiles:
        print(f"\n📊 {profile['name']}:")
        print(f"   Percentile: {profile['percentile']}")
        print(f"   Rank: {profile['rank']}")
        print(f"   Category: {profile['category']}")
        print(f"   Preferred branches: {profile['preferred_branches']}")
        
        recommendations = predictor.get_smart_recommendations(profile, top_n=8)
        
        print(f"\n   Top Recommendations:")
        for i, rec in enumerate(recommendations[:5], 1):
            print(f"   {i}. {rec['college_name']} - {rec['branch']}")
            print(f"      Tier: {rec['tier']}, Probability: {rec['probability']}, Tag: {rec['category_tag']}")

if __name__ == "__main__":
    main()
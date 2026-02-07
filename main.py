# smart_api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import joblib
import numpy as np
from datetime import datetime
import uvicorn
import pandas as pd

app = FastAPI(
    title="Smart College Admission Predictor",
    description="API with intelligent college tier-based recommendations",
    version="2.0.0"
)

# Load enhanced model
try:
    model_data = joblib.load('enhanced_college_predictor.joblib')
    predictor = type('Predictor', (), {})()  # Create dummy object
    
    # Load all components
    predictor.model = model_data['model']
    predictor.label_encoders = model_data['label_encoders']
    predictor.college_tier_map = model_data['college_tier_map']
    predictor.branch_demand_map = model_data['branch_demand_map']
    
    print("✅ Enhanced model loaded successfully!")
    print(f"   College tiers loaded: {len(predictor.college_tier_map)}")
    print(f"   Branch demand data: {len(predictor.branch_demand_map)}")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    predictor = None

# Pydantic models
class StudentProfile(BaseModel):
    percentile: float
    rank: int
    category: str
    gender: Optional[str] = "M"
    home_university: Optional[str] = None
    preferred_branches: Optional[List[str]] = []
    seat_type: Optional[str] = None
    location_preference: Optional[List[str]] = []  # New: Preferred locations

class SmartRecommendation(BaseModel):
    college_code: str
    college_name: str
    branch: str
    probability: float
    college_tier: str
    recommendation_score: float
    category_tag: str
    location: Optional[str] = None
    is_preferred_location: Optional[bool] = False

class SmartResponse(BaseModel):
    status: str
    student_caliber: str
    recommendations: List[SmartRecommendation]
    summary: dict
    timestamp: str

class CollegeTierInfo(BaseModel):
    tier: str
    description: str
    examples: List[str]

# Helper functions
def determine_student_caliber(percentile):
    """Determine student caliber based on percentile"""
    if percentile >= 99:
        return "TOP"
    elif percentile >= 95:
        return "HIGH"
    elif percentile >= 85:
        return "MEDIUM"
    elif percentile >= 70:
        return "AVERAGE"
    else:
        return "BELOW_AVERAGE"

def calculate_location_match(college_name, preferred_locations):
    """Check if college is in preferred location"""
    if not preferred_locations:
        return False, None
    
    college_name_upper = college_name.upper()
    for location in preferred_locations:
        if location.upper() in college_name_upper:
            return True, location
    
    # Common location mappings
    location_keywords = {
        'PUNE': ['PUNE', 'PIMPRI', 'KOTHRUD', 'SHIVAJINAGAR'],
        'MUMBAI': ['MUMBAI', 'BOMBAY', 'THANE', 'NAVI MUMBAI'],
        'DELHI': ['DELHI', 'NEW DELHI'],
        'BANGALORE': ['BANGALORE', 'BENGALURU'],
        'CHENNAI': ['CHENNAI', 'MADRAS']
    }
    
    for pref_loc in preferred_locations:
        pref_loc_upper = pref_loc.upper()
        if pref_loc_upper in location_keywords:
            for keyword in location_keywords[pref_loc_upper]:
                if keyword in college_name_upper:
                    return True, pref_loc
    
    return False, None

def filter_by_student_caliber(recommendations, student_caliber):
    """Filter recommendations based on student caliber"""
    tier_priority = {
        'TOP': ['TIER_1', 'TIER_2'],
        'HIGH': ['TIER_1', 'TIER_2', 'TIER_3'],
        'MEDIUM': ['TIER_2', 'TIER_3', 'TIER_4'],
        'AVERAGE': ['TIER_3', 'TIER_4'],
        'BELOW_AVERAGE': ['TIER_4']
    }
    
    allowed_tiers = tier_priority.get(student_caliber, ['TIER_4'])
    return [r for r in recommendations if r.get('college_tier') in allowed_tiers]

@app.get("/")
def home():
    return {
        "message": "Smart College Admission Predictor API",
        "version": "2.0.0",
        "features": [
            "College tier-based recommendations",
            "Student caliber matching",
            "Location preferences",
            "Smart ranking (not just probability)"
        ],
        "model_loaded": predictor is not None
    }

@app.get("/tiers")
def get_college_tiers():
    """Get information about college tiers"""
    tiers_info = {
        "TIER_1": {
            "description": "Premier institutes (IITs, NITs, top government colleges)",
            "expected_percentile": "98+",
            "examples": ["COEP Pune", "VJTI Mumbai", "IIT Bombay"]
        },
        "TIER_2": {
            "description": "Top government/autonomous colleges",
            "expected_percentile": "90-98",
            "examples": ["PCCoE Pune", "D.Y. Patil Pimpri", "AISSMS Pune"]
        },
        "TIER_3": {
            "description": "Good private/government colleges",
            "expected_percentile": "80-90",
            "examples": ["MIT Pune", "Sinhgad College", "Symbiosis"]
        },
        "TIER_4": {
            "description": "Other engineering colleges",
            "expected_percentile": "70-80",
            "examples": ["Regional colleges", "Newer institutes"]
        }
    }
    return tiers_info

@app.post("/predict/smart", response_model=SmartResponse)
def predict_smart(profile: StudentProfile):
    """Get smart recommendations considering college tiers and student caliber"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train first.")
    
    try:
        # Determine student caliber
        student_caliber = determine_student_caliber(profile.percentile)
        
        print(f"\n🎯 Smart prediction for {student_caliber} student:")
        print(f"   Percentile: {profile.percentile}")
        print(f"   Category: {profile.category}")
        print(f"   Preferred branches: {profile.preferred_branches}")
        print(f"   Location preference: {profile.location_preference}")
        
        # Prepare student profile dict
        student_data = {
            'percentile': profile.percentile,
            'rank': profile.rank,
            'category': profile.category,
            'preferred_branches': profile.preferred_branches
        }
        
        # Generate recommendations for each college-branch
        all_recommendations = []
        
        # Common branches (in practice, get from your data)
        common_branches = [
            'Computer Engineering', 'IT', 'Mechanical Engineering',
            'Civil Engineering', 'Electrical Engineering', 
            'Electronics & Telecommunication', 'Artificial Intelligence'
        ]
        
        # Filter branches by preference
        target_branches = common_branches
        if profile.preferred_branches:
            target_branches = [b for b in common_branches if b in profile.preferred_branches]
        
        for college_code, college_info in predictor.college_tier_map.items():
            college_name = college_info.get('name', 'Unknown College')
            
            # Check location preference
            location_match, matched_location = calculate_location_match(
                college_name, 
                profile.location_preference
            )
            
            for branch in target_branches:
                try:
                    # Prepare features for prediction
                    college_tier = college_info.get('tier', 'TIER_4')
                    college_priority = college_info.get('priority', 40)
                    
                    # Get branch demand
                    branch_info = predictor.branch_demand_map.get(branch, {})
                    branch_demand = branch_info.get('demand', 'MEDIUM')
                    
                    # Prepare feature dict
                    features_dict = {
                        'Rank': profile.rank,
                        'Score_Percentile': profile.percentile,
                        'Category_encoded': predictor.label_encoders['Category'].transform([profile.category])[0],
                        'Branch_Name_encoded': predictor.label_encoders['Branch_Name'].transform([branch])[0],
                        'College_Tier_encoded': predictor.label_encoders['College_Tier'].transform([college_tier])[0],
                        'Branch_Demand_encoded': predictor.label_encoders['Branch_Demand'].transform([branch_demand])[0],
                        'College_Priority': college_priority
                    }
                    
                    # Create feature array
                    feature_values = [features_dict[f] for f in predictor.model.feature_names_in_]
                    
                    # Predict base probability
                    base_prob = predictor.model.predict_proba([feature_values])[0][1]
                    
                    # Apply tier-based adjustments
                    adjusted_prob = base_prob
                    
                    # Adjust based on student caliber and college tier
                    if student_caliber == 'TOP':
                        if college_tier == 'TIER_1':
                            adjusted_prob = min(base_prob * 1.4, 0.97)
                        elif college_tier == 'TIER_2':
                            adjusted_prob = min(base_prob * 1.6, 0.99)
                        else:
                            adjusted_prob = min(base_prob * 2.0, 1.0)
                    
                    elif student_caliber == 'HIGH':
                        if college_tier == 'TIER_1':
                            adjusted_prob = base_prob * 1.1
                        elif college_tier == 'TIER_2':
                            adjusted_prob = min(base_prob * 1.3, 0.95)
                    
                    # Calculate recommendation score
                    # Weight: 50% probability, 30% college priority, 20% location match
                    recommendation_score = (
                        adjusted_prob * 0.5 + 
                        (college_priority / 100) * 0.3 + 
                        (0.2 if location_match else 0)
                    )
                    
                    # Determine category tag
                    if adjusted_prob >= 0.8:
                        tag = "Safe Bet"
                    elif adjusted_prob >= 0.6:
                        tag = "Good Match"
                    elif adjusted_prob >= 0.4:
                        tag = "Worth Trying"
                    elif adjusted_prob >= 0.2:
                        tag = "Ambitious"
                    else:
                        tag = "Long Shot"
                    
                    all_recommendations.append({
                        'college_code': college_code,
                        'college_name': college_name,
                        'branch': branch,
                        'probability': round(float(adjusted_prob), 3),
                        'college_tier': college_tier,
                        'recommendation_score': round(float(recommendation_score), 3),
                        'category_tag': tag,
                        'location': matched_location if location_match else "Other",
                        'is_preferred_location': location_match
                    })
                    
                except Exception as e:
                    continue
        
        # Filter by student caliber
        filtered_recommendations = filter_by_student_caliber(all_recommendations, student_caliber)
        
        # Sort by recommendation score (not just probability)
        filtered_recommendations.sort(key=lambda x: x['recommendation_score'], reverse=True)
        
        # Take top recommendations
        top_recommendations = filtered_recommendations[:15]
        
        # Generate summary
        summary = {
            'student_caliber': student_caliber,
            'total_recommendations': len(top_recommendations),
            'tier_distribution': {},
            'location_matches': sum(1 for r in top_recommendations if r['is_preferred_location'])
        }
        
        for rec in top_recommendations:
            tier = rec['college_tier']
            summary['tier_distribution'][tier] = summary['tier_distribution'].get(tier, 0) + 1
        
        print(f"\n   Generated {len(top_recommendations)} smart recommendations")
        print(f"   Tier distribution: {summary['tier_distribution']}")
        
        return {
            "status": "success",
            "student_caliber": student_caliber,
            "recommendations": top_recommendations,
            "summary": summary,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/compare")
def compare_colleges(
    percentile: float,
    rank: int,
    category: str,
    colleges: List[str],
    branch: str
):
    """Compare specific colleges for a student"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = []
        student_caliber = determine_student_caliber(percentile)
        
        for college_code in colleges:
            if college_code not in predictor.college_tier_map:
                continue
            
            college_info = predictor.college_tier_map[college_code]
            college_name = college_info.get('name', 'Unknown')
            college_tier = college_info.get('tier', 'TIER_4')
            
            # Prepare for prediction
            branch_info = predictor.branch_demand_map.get(branch, {})
            branch_demand = branch_info.get('demand', 'MEDIUM')
            
            features_dict = {
                'Rank': rank,
                'Score_Percentile': percentile,
                'Category_encoded': predictor.label_encoders['Category'].transform([category])[0],
                'Branch_Name_encoded': predictor.label_encoders['Branch_Name'].transform([branch])[0],
                'College_Tier_encoded': predictor.label_encoders['College_Tier'].transform([college_tier])[0],
                'Branch_Demand_encoded': predictor.label_encoders['Branch_Demand'].transform([branch_demand])[0],
                'College_Priority': college_info.get('priority', 40)
            }
            
            feature_values = [features_dict[f] for f in predictor.model.feature_names_in_]
            base_prob = predictor.model.predict_proba([feature_values])[0][1]
            
            # Adjust for student caliber
            if student_caliber == 'TOP' and college_tier in ['TIER_1', 'TIER_2']:
                adjusted_prob = min(base_prob * 1.5, 0.98)
            elif student_caliber == 'HIGH' and college_tier == 'TIER_2':
                adjusted_prob = min(base_prob * 1.2, 0.92)
            else:
                adjusted_prob = base_prob
            
            results.append({
                'college_code': college_code,
                'college_name': college_name,
                'branch': branch,
                'tier': college_tier,
                'probability': round(float(adjusted_prob), 3),
                'suitability': 'High' if adjusted_prob >= 0.6 else 'Medium' if adjusted_prob >= 0.3 else 'Low'
            })
        
        # Sort by probability
        results.sort(key=lambda x: x['probability'], reverse=True)
        
        return {
            'student_percentile': percentile,
            'student_caliber': student_caliber,
            'comparison': results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("\n" + "="*70)
    print("SMART COLLEGE ADMISSION PREDICTOR API")
    print("="*70)
    print("\nFeatures:")
    print("✅ College tier-based recommendations")
    print("✅ Student caliber matching")
    print("✅ Location preferences")
    print("✅ Smart ranking algorithm")
    print("\nEndpoints:")
    print("  POST /predict/smart - Get intelligent recommendations")
    print("  POST /predict/compare - Compare specific colleges")
    print("  GET /tiers - View college tier information")
    print("\nServer running at: http://localhost:8000")
    print("Documentation: http://localhost:8000/docs")
    print("="*70)
    
    # uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
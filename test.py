# test_smart_api.py
import requests
import json

def test_smart_predictions():
    """Test the smart prediction API"""
    base_url = "http://localhost:8000"
    
    print("Testing Smart College Recommendation API")
    print("="*60)
    
    # Test 1: TOP student (99.5 percentile)
    print("\n1. Testing TOP student (99.5 percentile):")
    top_student = {
        "percentile": 99.5,
        "rank": 1000,
        "category": "GOPENS",
        "preferred_branches": ["Computer Engineering", "IT"],
        "location_preference": ["Pune", "Mumbai"]
    }
    
    try:
        response = requests.post(f"{base_url}/predict/smart", json=top_student)
        
        if response.status_code == 200:
            data = response.json()
            print(f"   Student Caliber: {data['student_caliber']}")
            print(f"   Recommendations: {len(data['recommendations'])}")
            print(f"   Tier Distribution: {data['summary']['tier_distribution']}")
            
            print("\n   Top 5 recommendations:")
            for i, rec in enumerate(data['recommendations'][:5], 1):
                print(f"   {i}. {rec['college_name']} - {rec['branch']}")
                print(f"      Tier: {rec['college_tier']}, Score: {rec['recommendation_score']}")
                print(f"      Probability: {rec['probability']} ({rec['category_tag']})")
        else:
            print(f"   Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 2: Compare specific colleges
    print("\n2. Comparing specific colleges:")
    params = {
        "percentile": 96.0,
        "rank": 5000,
        "category": "GOBCS",
        "branch": "Computer Engineering",
        "colleges": ["6271", "6006", "01002", "02003"]  # Example college codes
    }
    
    try:
        response = requests.post(f"{base_url}/predict/compare", params=params)
        
        if response.status_code == 200:
            data = response.json()
            print(f"   Student: {data['student_percentile']} percentile ({data['student_caliber']})")
            print(f"   Branch: {params['branch']}")
            
            print("\n   College Comparison:")
            for comp in data['comparison']:
                print(f"   - {comp['college_name']}: {comp['probability']} ({comp['suitability']})")
        else:
            print(f"   Error: {response.status_code}")
            
    except Exception as e:
        print(f"   Error: {e}")

if __name__ == "__main__":
    test_smart_predictions()
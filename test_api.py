import requests
import json
from datetime import datetime

def test_api():
    base_url = "http://localhost:8000"
    
    print("=" * 70)
    print("ResearchMind AI - Backend API Diagnostic")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Base URL: {base_url}")
    print()
    
    # Test 1: Health check
    print("[1/4] Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        if response.status_code == 200:
            print("  ✓ Health check passed")
            print(f"    Status: {response.status_code}")
            print(f"    Response: {response.json()}")
        else:
            print(f"  ✗ Health check failed: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("  ✗ Cannot connect to backend - is it running?")
        return False
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False
    
    # Test 2: API docs
    print("\n[2/4] Testing API documentation endpoint...")
    try:
        response = requests.get(f"{base_url}/docs", timeout=5)
        if response.status_code == 200:
            print("  ✓ API docs accessible")
        else:
            print(f"  ✗ API docs failed: {response.status_code}")
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    # Test 3: OpenAPI schema
    print("\n[3/4] Testing OpenAPI schema...")
    try:
        response = requests.get(f"{base_url}/openapi.json", timeout=5)
        if response.status_code == 200:
            schema = response.json()
            paths = list(schema.get("paths", {}).keys())
            print(f"  ✓ OpenAPI schema loaded")
            print(f"    Available endpoints: {len(paths)}")
            print(f"    Endpoints: {', '.join(paths[:10])}...")
        else:
            print(f"  ✗ OpenAPI failed: {response.status_code}")
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    # Test 4: Query analysis endpoint
    print("\n[4/4] Testing query analysis...")
    try:
        test_query = "What is agentic AI?"
        response = requests.post(
            f"{base_url}/analyze",
            json={"query": test_query},
            timeout=10
        )
        if response.status_code == 200:
            result = response.json()
            print("  ✓ Query analysis succeeded")
            print(f"    Domain: {result.get('domain')}")
            print(f"    Intent: {result.get('intent')}")
            print(f"    Complexity: {result.get('complexity')}")
        else:
            print(f"  ✗ Analysis failed: {response.status_code}")
            print(f"    Response: {response.text[:200]}")
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    print("\n" + "=" * 70)
    print("Diagnostic complete")
    print("=" * 70)
    return True

if __name__ == "__main__":
    test_api()

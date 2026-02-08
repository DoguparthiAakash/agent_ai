import requests
import time

print("Testing Server Separation...")
print("=" * 50)

# Test Chat Server (Port 8000)
print("\n1. Testing Chat Server (Port 8000)...")
try:
    # Test if static files are served
    response = requests.get("http://localhost:8000/", timeout=2)
    if response.status_code == 200:
        print("   ✓ Chat Server is serving the UI")
    else:
        print(f"   ✗ Chat Server returned {response.status_code}")
except Exception as e:
    print(f"   ✗ Chat Server not accessible: {e}")

try:
    # Test chat endpoint
    response = requests.post("http://localhost:8000/api/chat", 
                            json={"message": "test"}, timeout=2)
    if response.status_code in [200, 422]:
        print("   ✓ /api/chat endpoint exists")
    else:
        print(f"   ✗ /api/chat returned {response.status_code}")
except Exception as e:
    print(f"   ✗ /api/chat not accessible: {e}")

# Test Training Server (Port 8001)
print("\n2. Testing Training Server (Port 8001)...")
try:
    # Test status endpoint
    response = requests.get("http://localhost:8001/api/status", timeout=2)
    if response.status_code == 200:
        print("   ✓ /api/status endpoint exists")
        data = response.json()
        print(f"      Model exists: {data.get('model_exists', False)}")
    else:
        print(f"   ✗ /api/status returned {response.status_code}")
except Exception as e:
    print(f"   ✗ Training Server not accessible: {e}")

try:
    # Test jobs endpoint
    response = requests.get("http://localhost:8001/api/jobs", timeout=2)
    if response.status_code == 200:
        print("   ✓ /api/jobs endpoint exists")
    else:
        print(f"   ✗ /api/jobs returned {response.status_code}")
except Exception as e:
    print(f"   ✗ /api/jobs not accessible: {e}")

print("\n" + "=" * 50)
print("\nREMEMBER:")
print("- Access the UI at: http://localhost:8000")
print("- Port 8001 is for backend training only (no UI)")
print("- The UI will automatically use port 8001 for training")

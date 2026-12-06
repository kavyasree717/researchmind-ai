import subprocess
import socket
import requests

def test_connectivity():
    print("=" * 70)
    print("Connectivity Test")
    print("=" * 70)
    
    # Test 1: Port availability
    print("\n[1] Port 8000 Status:")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex(('127.0.0.1', 8000))
    if result == 0:
        print("  ✓ Port 8000 is open and listening")
    else:
        print("  ✗ Port 8000 is not responding")
        print("    Is the backend server running?")
        return False
    sock.close()
    
    # Test 2: HTTP response
    print("\n[2] HTTP Response Test:")
    try:
        response = requests.get("http://127.0.0.1:8000/health", timeout=3)
        print(f"  ✓ HTTP {response.status_code} response received")
        print(f"    Content-Type: {response.headers.get('content-type')}")
        print(f"    Response time: {response.elapsed.total_seconds():.3f}s")
    except Exception as e:
        print(f"  ✗ HTTP request failed: {e}")
        return False
    
    # Test 3: Check if backend process is running
    print("\n[3] Backend Process:")
    try:
        result = subprocess.run(
            ["Get-Process", "python", "-ErrorAction", "SilentlyContinue"],
            shell=True,
            capture_output=True,
            text=True
        )
        if "python" in result.stdout.lower():
            print("  ✓ Python process(es) running:")
            for line in result.stdout.splitlines():
                if "python" in line.lower():
                    print(f"    {line.strip()}")
    except:
        pass
    
    print("\n" + "=" * 70)
    print("✓ Backend is accessible")
    print("=" * 70)
    return True

if __name__ == "__main__":
    test_connectivity()

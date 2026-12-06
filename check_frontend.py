import os
import json
from pathlib import Path

def check_frontend_config():
    print("=" * 70)
    print("Frontend Configuration Check")
    print("=" * 70)
    
    frontend_path = Path("../frontend")
    if not frontend_path.exists():
        print("✗ Frontend directory not found at ../frontend")
        return
    
    # Check for .env files
    env_files = [".env", ".env.local", ".env.development", ".env.production"]
    print("\n[1] Environment Files:")
    for env_file in env_files:
        env_path = frontend_path / env_file
        if env_path.exists():
            print(f"  ✓ Found {env_file}")
            with open(env_path) as f:
                content = f.read()
                if "API" in content or "BACKEND" in content or "BASE_URL" in content:
                    print(f"    Contains API configuration")
                    for line in content.splitlines():
                        if any(keyword in line for keyword in ["API", "BACKEND", "BASE_URL", "SERVER"]):
                            print(f"    {line}")
        else:
            print(f"  - {env_file} not found")
    
    # Check package.json for API URL
    print("\n[2] Package.json:")
    pkg_path = frontend_path / "package.json"
    if pkg_path.exists():
        with open(pkg_path) as f:
            pkg = json.load(f)
            print(f"  Name: {pkg.get('name')}")
            print(f"  Version: {pkg.get('version')}")
            
            # Check scripts
            scripts = pkg.get('scripts', {})
            print(f"  Scripts: {', '.join(scripts.keys())}")
            
            # Check for API proxy config
            if 'proxy' in pkg:
                print(f"  Proxy: {pkg['proxy']}")
    
    # Check for config files
    print("\n[3] Configuration Files:")
    config_files = [
        "vite.config.js", "vite.config.ts",
        "next.config.js", "next.config.mjs",
        "webpack.config.js",
        "src/config.js", "src/config.ts",
        "src/api.js", "src/api.ts",
        "src/services/api.js", "src/services/api.ts"
    ]
    
    for config_file in config_files:
        config_path = frontend_path / config_file
        if config_path.exists():
            print(f"  ✓ Found {config_file}")
            # Look for API URL patterns
            with open(config_path) as f:
                content = f.read()
                if any(keyword in content for keyword in ["localhost:8000", "api.", "BASE_URL", "API_URL"]):
                    print(f"    Contains API configuration")
                    for line in content.splitlines():
                        if any(keyword in line for keyword in ["localhost:8000", "BASE_URL", "API_URL", "proxy"]):
                            print(f"    {line.strip()}")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    check_frontend_config()

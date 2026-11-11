import requests
import os
from dotenv import load_dotenv
load_dotenv()

# Repository details
token = os.environ.get("GITHUB_TOKEN")
owner = "marimo-team"
repo = "marimo"


headers = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
}
if token:
    headers["Authorization"] = f"Bearer {token}"

url = f"https://api.github.com/repos/{owner}/{repo}/issues"

params = {
    "state": "closed",
    "sort": "updated",
    "per_page": 100,
    # add author filter to get issues created by non-bot users
    "author": "!bot"
}

response = requests.get(url, headers=headers, params=params, timeout=10)

if response.status_code == 200:
    issues = response.json()
    for issue in issues:
        if 'pull_request' in issue:  # Exclude pull requests
            continue
        print(f"Issue {issue['number']}: {issue['title']}")

print("token loaded:", token is not None)
print("rate limit:", response.headers.get("X-RateLimit-Limit"))
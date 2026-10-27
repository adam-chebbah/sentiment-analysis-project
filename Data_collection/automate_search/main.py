import requests

try:
    with open('SERP_API_KEY', 'r', encoding='utf-8') as f:
        API_KEY = f.read().strip()
except FileNotFoundError:
    print("Error: The file 'API_KEY' was not found.")
    exit()

# FIX: Removed the internal single quotes (') surrounding the query string
search_query = 'site:facebook.com وش رايكم في livan x3 pro'

url = 'https://serpapi.com/search'

params = {
    'q': search_query,
    'api_key': API_KEY,
    'engine': 'google',
    'google_domain': 'google.dz',
    'gl': 'dz',
    'hl': 'ar'
}

print("Sending optimized query request to SerpApi...")
response = requests.get(url, params=params)

try:
    results = response.json()
    
    if 'organic_results' in results:
        print("\n--- Links Successfully Extracted ---")
        for item in results['organic_results']:
            if 'facebook' in item.get('link') and 'posts' in item.get('link'):
                print(f"Title: {item.get('title')}")
                print(f"Link: {item.get('link')}\n---")

    else:
        print("No search results found. Check account limits or raw content.")
        print(response.text[:500])

except requests.exceptions.JSONDecodeError:
    print("\n[Parsing Error] System returned non-JSON structure. Raw details below:")
    print(response.text[:1000])
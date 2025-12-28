import wikipediaapi
import requests
from bs4 import BeautifulSoup

class DataCollector:
    def __init__(self):
        self.wiki = wikipediaapi.Wikipedia(
            user_agent='SailAI/1.0 (http://example.com/sail_ai)',
            language='en'
        )

    def collect_from_wikipedia(self, topic):
        """Fetches summary and content from a Wikipedia topic."""
        print(f"Fetching Wikipedia page for: {topic}")
        page = self.wiki.page(topic)
        
        if not page.exists():
            print(f"Page '{topic}' does not exist.")
            return None
        
        # Combine summary and full text
        content = f"Title: {page.title}\n\nSummary:\n{page.summary}\n\nContent:\n{page.text}"
        return content

    def collect_from_url(self, url):
        """Fetches text content from a generic URL."""
        print(f"Fetching content from URL: {url}")
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract text from paragraphs
            paragraphs = soup.find_all('p')
            text = "\n\n".join([p.get_text() for p in paragraphs])
            
            return f"Source: {url}\n\n{text}"
        except Exception as e:
            print(f"Failed to fetch URL {url}: {e}")
            return None

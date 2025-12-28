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
            print(f"Page '{topic}' does not exist. Trying search...")
            try:
                # Fallback: Search for the topic
                search_url = "https://en.wikipedia.org/w/api.php"
                params = {
                    "action": "opensearch",
                    "search": topic,
                    "limit": 1,
                    "namespace": 0,
                    "format": "json"
                }
                # Wikipedia requires a User-Agent
                headers = {
                    'User-Agent': 'SailAI/1.0 (http://example.com/sail_ai)'
                }
                response = requests.get(search_url, params=params, headers=headers)
                
                try:
                    data = response.json()
                except ValueError:
                    print(f"Invalid JSON response: {response.text[:200]}")
                    return None
                
                if data and len(data) > 1 and data[1]:
                    best_match = data[1][0]
                    print(f"Found best match: {best_match}")
                    page = self.wiki.page(best_match)
                else:
                    print("No search results found.")
                    return None
            except Exception as e:
                print(f"Search failed: {e}")
                return None

        if not page.exists():
             print(f"Page '{topic}' (or match) does not exist.")
             return None
        
        # Combine summary and full text
        content = f"Title: {page.title}\n\nSummary:\n{page.summary}\n\nContent:\n{page.text}"
        return content

    def collect_from_url(self, url):
        """Fetches text content from a generic URL."""
        print(f"Fetching content from URL: {url}")
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove scripts and styles
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Extract text from paragraphs and headers
            text_blocks = []
            
            # Get title
            if soup.title:
                text_blocks.append(f"Title: {soup.title.string}")
            
            # Get main content
            for element in soup.find_all(['h1', 'h2', 'h3', 'p']):
                text = element.get_text().strip()
                if len(text) > 20: # Filter short snippets
                    text_blocks.append(text)
            
            content = "\n\n".join(text_blocks)
            return f"Source: {url}\n\n{content}"
        except Exception as e:
            print(f"Failed to fetch URL {url}: {e}")
            return None

    def get_category_domains(self, category):
        """Returns a search query suffix for specific categories."""
        category = category.lower()
        if category == 'science':
            return " (site:nasa.gov OR site:science.gov OR site:nature.com OR site:sciencedirect.com)"
        elif category == 'history':
            return " (site:loc.gov OR site:archives.gov OR site:history.com OR site:britannica.com)"
        elif category == 'math':
            return " (site:mathworld.wolfram.com OR site:arxiv.org OR site:khanacademy.org)"
        elif category == 'code':
            return " (site:github.com OR site:stackoverflow.com OR site:docs.python.org OR site:geeksforgeeks.org)"
        elif category == 'grammar':
            return " (site:merriam-webster.com OR site:grammarly.com OR site:cambridge.org)"
        return ""

    def search_and_collect(self, topic, category="text", max_results=5):
        """Searches the web and aggregates content from multiple sources."""
        print(f"Starting multi-source collection for: {topic} (Category: {category})")
        aggregated_content = []
        
        # 1. Try Wikipedia First (High Quality)
        wiki_content = self.collect_from_wikipedia(topic)
        if wiki_content:
            aggregated_content.append(f"--- WIKIPEDIA: {topic} ---\n{wiki_content}")
            print("Added Wikipedia content.")
        
        # 2. Search Web for more sources
        try:
            from duckduckgo_search import DDGS
            
            # Construct Query with Domain Filter
            domain_suffix = self.get_category_domains(category)
            search_query = f"{topic}{domain_suffix}"
            print(f"Searching web: '{search_query}'")
            
            with DDGS() as ddgs:
                results = list(ddgs.text(search_query, max_results=max_results))
                
            for r in results:
                url = r['href']
                title = r['title']
                print(f"Found source: {title} ({url})")
                
                # Skip if it's Wikipedia (already handled)
                if "wikipedia.org" in url:
                    continue
                    
                content = self.collect_from_url(url)
                if content and len(content) > 500: # Ensure substantial content
                    aggregated_content.append(f"--- WEB SOURCE: {title} ---\n{content}")
                    print(f"Added content from: {url}")
                else:
                    print(f"Skipped (low content/error): {url}")
                    
        except ImportError:
            print("duckduckgo-search not installed. Skipping web search.")
        except Exception as e:
            print(f"Web search failed: {e}")
            
        if not aggregated_content:
            return None
            
        return "\n\n" + "="*50 + "\n\n".join(aggregated_content)

    def collect_instructions(self, category):
        """Generates or fetches instruction pairs (Q&A) for a category."""
        instructions = []
        
        if category == 'math':
            print("Generating synthetic Math instructions...")
            import random
            
            # 1. Addition
            for _ in range(50):
                a, b = random.randint(1, 100), random.randint(1, 100)
                instructions.append({
                    "instruction": f"What is {a} + {b}?",
                    "response": f"The answer is {a + b}."
                })
                instructions.append({
                    "instruction": f"Calculate the sum of {a} and {b}.",
                    "response": f"{a} + {b} equals {a + b}."
                })
                
            # 2. Subtraction
            for _ in range(50):
                a, b = random.randint(1, 100), random.randint(1, 100)
                if a < b: a, b = b, a
                instructions.append({
                    "instruction": f"What is {a} - {b}?",
                    "response": f"The answer is {a - b}."
                })
                
            # 3. Multiplication
            for _ in range(50):
                a, b = random.randint(1, 12), random.randint(1, 12)
                instructions.append({
                    "instruction": f"What is {a} * {b}?",
                    "response": f"The answer is {a * b}."
                })
                
            print(f"Generated {len(instructions)} math instructions.")
            
        elif category == 'code':
            # Basic Python Q&A
            instructions = [
                {"instruction": "How do I print in Python?", "response": "You use the print() function. Example: print('Hello')"},
                {"instruction": "Define a function in Python.", "response": "Use the def keyword. Example: def my_func(): pass"},
                {"instruction": "What is a list?", "response": "A list is a mutable sequence. Example: my_list = [1, 2, 3]"}
            ]
            
        else:
            # General Chat
            instructions = [
                {"instruction": "Hello", "response": "Hello! I am Sail, your AI assistant."},
                {"instruction": "Who are you?", "response": "I am Sail, an AI agent trained to assist you."},
                {"instruction": "What can you do?", "response": "I can answer questions, write code, and help with tasks."}
            ]
            
        return instructions

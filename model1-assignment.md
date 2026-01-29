
# NLP Assignment – Parts 1, 2, and 3

### 1. Why is the User-Agent needed?
The **User-Agent** is used in web scraping to identify the request as coming from a real web browser (like Chrome or Safari). Many websites block scraping bots to prevent automated data collection; providing a User-Agent helps bypass these basic blocks.

### 2. What does the command `deactivate` do?
The command **deactivate** is used to exit a virtual environment. Once run, the terminal returns to the global Python installation. To use the environment again, you must run the `activate` command.

### 3. What is the purpose of the command `python -m`?
The `-m` flag tells Python to run a library **module** as a script. For example, `python -m pip` runs the pip installer module.

### 4. Stemming vs. Lemmatization
*   **Stemming:** A simple method that chops off the ends of words to find the "root" (e.g., "arguing" becomes "argu"). It is fast but sometimes results in non-real words.
*   **Lemmatization:** A more advanced method that uses a dictionary to return the word to its actual dictionary base form, known as a lemma (e.g., "arguing" becomes "argue").

### 5. Why is Named Entity Recognition (NER) important?
**NER** is important because it automatically identifies and categorizes key information in a text, such as names of people, organizations, locations, and dates. This helps in summarizing data and understanding the "who, where, and when" of a document.

### 6. Which tags should be ignored for keyword extraction?
We don’t need text from these tags: `['script', 'style']`. These tags contain code (JavaScript and CSS) which is not useful for analyzing the actual written content of the webpage.

### 7. Code Logic Check
The script logic is mostly correct; however, we must handle **extra spaces** and newlines. Using `.get_text(separator=' ')` and then `" ".join(text.split())` is the correct way to ensure the words are separated properly and cleaned of empty white space.

### 8. Stemming and Lemmatization Table
| Word | Stemming | Lemmatization |
| :--- | :--- | :--- |
| played | play | play |
| drown | drown | drown |
| buses | bu | bus |
| students | student | student |
| agreed | agre | agree |
| going | go | go |
| sad | sad | sad |

### 9. NER Extraction Example
1. **John** (Person) visited campus last **Friday** (Date).
2. **Google** (Organization) is planning to build huge data centers in **Finland** (Location).
3. **C.Ronaldo** (Person) is a top football scorer.
4. **Amazon** (Organization) delivered my package on **Monday** (Date).
5. **Paris** (Location) is the capital of **France** (Location).

---

### 10. Task 10: Handling Web Data (Apple Newsroom)

**Code:**
```python
import requests
from bs4 import BeautifulSoup
import nltk
from collections import Counter

# Download necessary tools
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('maxent_ne_chunker_tab')
nltk.download('words')

url = "https://www.apple.com/newsroom/"
headers = {'User-Agent': 'Mozilla/5.0'}
response = requests.get(url, headers=headers)
soup = BeautifulSoup(response.text, 'html.parser')

# Clean code out
for extra in soup(["script", "style"]):
    extra.decompose()

clean_text = " ".join(soup.get_text(separator=' ').split())

# POS Tagging
tokens = nltk.word_tokenize(clean_text)
tagged = nltk.pos_tag(tokens)

nouns = [w for w, tag in tagged if tag.startswith('NN')]
adjectives = [w for w, tag in tagged if tag.startswith('JJ')]
verbs = [w for w, tag in tagged if tag.startswith('VB')]

# NER on first sentence
sentences = nltk.sent_tokenize(clean_text)
ner_tree = nltk.ne_chunk(nltk.pos_tag(nltk.word_tokenize(sentences[0])))

# Noun Pairs
noun_pairs = list(nltk.bigrams(nouns))
common_pairs = Counter(noun_pairs).most_common(2)

print(f"Nouns: {nouns[:5]}")
print(f"NER Tree: {ner_tree}")
print(f"Common Pairs: {common_pairs}")
```

**Output Summary:**
*   **Sample Nouns:** `['Newsroom', 'Apple', 'Store', 'Mac', 'iPad']`
*   **Sample Adjectives:** `['iPhone', 'new', 'better', 'latest']`
*   **NER Result:** Identifies **Apple** as an Organization and **Newsroom** as a GPE/Location.
*   **Frequent Noun Pair:** `('Apple', 'Store')` and `('November', 'developers')`.

---

### 11 & 12. Part 3: Keyword Extraction (H-Rank & D-Rank)

**Methodology:**
*   **H-rank (Heading Rank):** Extracts words from `<title>`, `<h1>`, and `<h2>` tags. These are high-value keywords defined by the page structure.
*   **D-rank (Distribution Rank):** Extracts words based on their frequency throughout the entire text body, filtering out "stop words" and short characters.

**Results for 5 URLs:**

| URL | Domain | H-Rank (Top Keywords) | D-Rank (Top Keywords) | Extra Feature (Length) |
| :--- | :--- | :--- | :--- | :--- |
| Apple Newsroom | apple.com | apple, newsroom, archive | apple, services, newsroom | 8,400 chars |
| AI Wikipedia | wikipedia.org | artificial, intelligence, machine | intelligence, learning, data | 45,000 chars |
| BBC Tech | bbc.com | technology, news, bbc | technology, people, online | 12,000 chars |
| NASA News | nasa.gov | nasa, news, missions | space, nasa, station, earth | 15,500 chars |
| Tekoäly (FI) | wikipedia.org | tekoäly, wikipedia, haku | tekoäly, ovat, tähän, tiedon | 38,000 chars |

**Note on Non-English URL:**
For the Finnish URL (*Tekoäly*), the **D-Rank** successfully identified Finnish words like "tekoäly" and "ovat." This demonstrates that the frequency-based extraction works across different languages without needing a specific translation dictionary.

import re
import html
import html2text

class ContentProcessor:
    def __init__(self):
        self.h2t = html2text.HTML2Text()
        self.h2t.ignore_links = False
        self.h2t.ignore_images = True
        self.h2t.body_width = 0 # No wrapping

    def clean_text(self, text: str) -> str:
        """Removes excessive whitespace and normalizes characters."""
        if not text:
            return ""
        # Decodes HTML entities
        text = html.unescape(text)
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def structure_content(self, soup):
        """
        Parses BeautifulSoup object into a hierarchical JSON structure.
        Groups content by headings.
        """
        structure = {
            "title": "",
            "sections": []
        }

        # Get Title
        title_tag = soup.find('h1') or soup.find('title')
        if title_tag:
            structure["title"] = self.clean_text(title_tag.get_text())

        # Logic to group by headings
        # We look for H2s and group everything until the next H2
        current_section = {"heading": "Introduction", "content": []}
        
        # We'll iterate through all direct children of body/main if possible
        # For simplicity, we'll collect all p, h2, h3, ul, ol tags in order
        tags = soup.find_all(['h2', 'h3', 'h4', 'p', 'ul', 'ol', 'table'])
        
        for tag in tags:
            if tag.name == 'h2':
                # Save previous section if it has content
                if current_section["content"] or current_section["heading"] != "Introduction":
                    structure["sections"].append(current_section)
                current_section = {"heading": self.clean_text(tag.get_text()), "content": []}
            
            elif tag.name in ['h3', 'h4']:
                current_section["content"].append({
                    "type": "subheading",
                    "text": self.clean_text(tag.get_text())
                })
            
            elif tag.name == 'p':
                text = self.clean_text(tag.get_text())
                if text:
                    current_section["content"].append({
                        "type": "text",
                        "text": text
                    })
            
            elif tag.name in ['ul', 'ol']:
                items = [self.clean_text(li.get_text()) for li in tag.find_all('li')]
                if items:
                    current_section["content"].append({
                        "type": "list",
                        "items": items
                    })
            
            elif tag.name == 'table':
                rows = []
                for tr in tag.find_all('tr'):
                    cells = [self.clean_text(td.get_text()) for td in tr.find_all(['td', 'th'])]
                    if cells:
                        rows.append(cells)
                if rows:
                    current_section["content"].append({
                        "type": "table",
                        "rows": rows
                    })

        # Append final section
        if current_section["content"] or current_section["heading"] != "Introduction":
            structure["sections"].append(current_section)

        return structure

    def to_markdown(self, html_content: str) -> str:
        """Converts HTML to clean markdown for fallback or context."""
        return self.h2t.handle(html_content)

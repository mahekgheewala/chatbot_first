import re
import logging
from enum import Enum
from typing import Optional, Dict, Tuple
from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

class ImageCategory(Enum):
    """Image classification categories"""
    DECORATIVE = "decorative"
    TEXT = "text"
    MEANINGFUL = "meaningful"
    UNCERTAIN = "uncertain"

class ImageMetadata:
    """Container for image metadata"""
    def __init__(self, url: str, source_page_url: str):
        self.url = url
        self.source_page_url = source_page_url
        self.alt_text: Optional[str] = None
        self.width: Optional[int] = None
        self.height: Optional[int] = None
        self.filename: Optional[str] = None
        self.file_extension: Optional[str] = None
        self.css_classes: list = []
        self.surrounding_text: Optional[str] = None
        self.parent_element: Optional[str] = None
        self.figcaption: Optional[str] = None
        self.is_responsive_source: bool = False
        self.classification: ImageCategory = ImageCategory.UNCERTAIN
        self.confidence: float = 0.0
        self.processing_status: str = "pending"  # pending, downloaded, failed, completed
        self.local_path: Optional[str] = None
        self.file_size: Optional[int] = None
        
    def to_dict(self) -> Dict:
        """Convert to dictionary for storage"""
        return {
            "url": self.url,
            "source_page_url": self.source_page_url,
            "alt_text": self.alt_text,
            "width": self.width,
            "height": self.height,
            "filename": self.filename,
            "file_extension": self.file_extension,
            "css_classes": self.css_classes,
            "surrounding_text": self.surrounding_text,
            "parent_element": self.parent_element,
            "figcaption": self.figcaption,
            "is_responsive_source": self.is_responsive_source,
            "classification": self.classification.value,
            "confidence": self.confidence,
            "processing_status": self.processing_status,
            "local_path": self.local_path,
            "file_size": self.file_size,
        }
    
    @staticmethod
    def from_dict(data: Dict) -> 'ImageMetadata':
        """Create ImageMetadata from dictionary"""
        img = ImageMetadata(data.get("url", ""), data.get("source_page_url", ""))
        img.alt_text = data.get("alt_text")
        img.width = data.get("width")
        img.height = data.get("height")
        img.filename = data.get("filename")
        img.file_extension = data.get("file_extension")
        img.css_classes = data.get("css_classes", [])
        img.surrounding_text = data.get("surrounding_text")
        img.parent_element = data.get("parent_element")
        img.figcaption = data.get("figcaption")
        img.is_responsive_source = data.get("is_responsive_source", False)
        img.classification = ImageCategory(data.get("classification", "uncertain"))
        img.confidence = data.get("confidence", 0.0)
        img.processing_status = data.get("processing_status", "pending")
        img.local_path = data.get("local_path")
        img.file_size = data.get("file_size")
        return img

class ImageDiscoverer:
    """Discovers images in HTML content"""
    
    def __init__(self, base_url: str):
        self.base_url = base_url
        
    def discover_images(self, soup: BeautifulSoup) -> list:
        """
        Extract all images from soup object.
        Returns list of ImageMetadata objects.
        """
        images = []
        
        # Discover <img> tags
        for img_tag in soup.find_all('img'):
            img_metadata = self._extract_img_metadata(img_tag)
            if img_metadata:
                images.append(img_metadata)
        
        # Discover <picture> elements (responsive images)
        for picture_tag in soup.find_all('picture'):
            img_metadata = self._extract_picture_metadata(picture_tag)
            images.extend(img_metadata)
        
        # Discover <figure> elements
        for figure_tag in soup.find_all('figure'):
            img_metadata = self._extract_figure_metadata(figure_tag)
            images.extend(img_metadata)
        
        # Discover background images in inline styles
        bg_images = self._extract_background_images(soup)
        images.extend(bg_images)
        
        return images
    
    def _extract_img_metadata(self, img_tag: Tag) -> Optional[ImageMetadata]:
        """Extract metadata from <img> tag"""
        src = img_tag.get('src')
        if not src:
            return None
        
        # Convert relative URLs to absolute
        src = urljoin(self.base_url, src)
        
        img = ImageMetadata(src, self.base_url)
        img.alt_text = img_tag.get('alt')
        
        # Extract dimensions
        width = img_tag.get('width')
        height = img_tag.get('height')
        if width:
            try:
                img.width = int(width)
            except ValueError:
                pass
        if height:
            try:
                img.height = int(height)
            except ValueError:
                pass
        
        # Extract CSS classes
        class_attr = img_tag.get('class', [])
        img.css_classes = class_attr if isinstance(class_attr, list) else class_attr.split()
        
        # Extract parent element info
        parent = img_tag.parent
        if parent:
            img.parent_element = parent.name
        
        # Extract surrounding context
        img.surrounding_text = self._get_surrounding_text(img_tag)
        
        # Extract filename
        self._extract_filename_info(src, img)
        
        return img
    
    def _extract_picture_metadata(self, picture_tag: Tag) -> list:
        """Extract metadata from <picture> element (responsive images)"""
        images = []
        
        # Extract all source URLs
        for source_tag in picture_tag.find_all('source'):
            src = source_tag.get('srcset')
            if src:
                # srcset can contain multiple URLs separated by commas
                urls = [url.strip().split()[0] for url in src.split(',')]
                for url in urls:
                    url = urljoin(self.base_url, url)
                    img = ImageMetadata(url, self.base_url)
                    img.is_responsive_source = True
                    
                    # Extract filename
                    self._extract_filename_info(url, img)
                    images.append(img)
        
        # Also check for <img> tag inside <picture>
        img_tag = picture_tag.find('img')
        if img_tag:
            img = self._extract_img_metadata(img_tag)
            if img:
                img.is_responsive_source = True
                images.append(img)
        
        return images
    
    def _extract_figure_metadata(self, figure_tag: Tag) -> list:
        """Extract metadata from <figure> element"""
        images = []
        
        # Get figcaption
        figcaption = figure_tag.find('figcaption')
        figcaption_text = None
        if figcaption:
            figcaption_text = figcaption.get_text(strip=True)
        
        # Extract images
        for img_tag in figure_tag.find_all('img'):
            img = self._extract_img_metadata(img_tag)
            if img and figcaption_text:
                img.figcaption = figcaption_text
            if img:
                images.append(img)
        
        return images
    
    def _extract_background_images(self, soup: BeautifulSoup) -> list:
        """Extract background images from inline styles"""
        images = []
        
        # Find all elements with style attribute
        for element in soup.find_all(style=re.compile(r'background')):
            style = element.get('style', '')
            
            # Extract URL from background or background-image
            urls = re.findall(r'url\([\'"]?([^\)\'\"]+)[\'"]?\)', style)
            for url in urls:
                url = urljoin(self.base_url, url)
                img = ImageMetadata(url, self.base_url)
                
                # Background images are almost always decorative
                img.parent_element = element.name
                self._extract_filename_info(url, img)
                images.append(img)
        
        return images
    
    def _extract_filename_info(self, url: str, img_metadata: ImageMetadata):
        """Extract filename and extension from URL"""
        try:
            # Remove query parameters
            path = url.split('?')[0]
            # Get last part of path
            filename = path.split('/')[-1]
            img_metadata.filename = filename
            
            # Extract extension
            if '.' in filename:
                img_metadata.file_extension = filename.split('.')[-1].lower()
        except Exception as e:
            logger.debug(f"Error extracting filename from {url}: {e}")
    
    def _get_surrounding_text(self, img_tag: Tag, context_length: int = 200) -> Optional[str]:
        """Extract text surrounding the image for context"""
        parent = img_tag.parent
        if not parent:
            return None
        
        # Get text from parent
        text = parent.get_text(strip=True)
        if len(text) > context_length:
            # Get surrounding text intelligently
            text = text[:context_length]
        
        return text if text else None

class ImageClassifier:
    """Classifies images based on rules and heuristics"""
    
    # Keywords for classification
    DECORATIVE_KEYWORDS = {
        'logo', 'icon', 'banner', 'bg', 'background', 'decoration',
        'social', 'avatar', 'profile', 'icon-', 'sprite', 'pattern',
        'divider', 'separator', 'arrow', 'bullet', 'pin', 'marker'
    }
    
    TEXT_KEYWORDS = {
        'screenshot', 'document', 'certificate', 'slide', 'presentation',
        'table', 'chart', 'graph', 'data', 'report'
    }
    
    MEANINGFUL_KEYWORDS = {
        'diagram', 'flowchart', 'infographic', 'process', 'tutorial',
        'guide', 'product', 'solution', 'architecture', 'workflow',
        'example', 'illustration', 'drawing'
    }
    
    def classify(self, img_metadata: ImageMetadata) -> ImageCategory:
        """
        Classify an image using rule-based logic.
        Returns (category, confidence_score)
        """
        score = self._calculate_classification_score(img_metadata)
        
        if score['decorative'] > 0.7:
            img_metadata.classification = ImageCategory.DECORATIVE
            img_metadata.confidence = score['decorative']
        elif score['text'] > 0.7:
            img_metadata.classification = ImageCategory.TEXT
            img_metadata.confidence = score['text']
        elif score['meaningful'] > 0.7:
            img_metadata.classification = ImageCategory.MEANINGFUL
            img_metadata.confidence = score['meaningful']
        else:
            img_metadata.classification = ImageCategory.UNCERTAIN
            img_metadata.confidence = max(score.values())
        
        return img_metadata.classification
    
    def _calculate_classification_score(self, img: ImageMetadata) -> Dict[str, float]:
        """Calculate classification scores for each category"""
        scores = {
            'decorative': 0.0,
            'text': 0.0,
            'meaningful': 0.0
        }
        
        # Analyze filename
        filename_lower = img.filename.lower() if img.filename else ""
        
        for keyword in self.DECORATIVE_KEYWORDS:
            if keyword in filename_lower:
                scores['decorative'] += 0.3
        
        for keyword in self.TEXT_KEYWORDS:
            if keyword in filename_lower:
                scores['text'] += 0.3
        
        for keyword in self.MEANINGFUL_KEYWORDS:
            if keyword in filename_lower:
                scores['meaningful'] += 0.3
        
        # Analyze alt text
        alt_text_lower = img.alt_text.lower() if img.alt_text else ""
        
        if not img.alt_text or img.alt_text.lower() in ['image', 'photo', 'picture', '']:
            scores['decorative'] += 0.2
        elif 'screenshot' in alt_text_lower or 'document' in alt_text_lower:
            scores['text'] += 0.25
        elif len(img.alt_text) > 20:  # Longer alt text usually means meaningful
            scores['meaningful'] += 0.25
        else:
            scores['meaningful'] += 0.15
        
        # Analyze dimensions
        if img.width and img.height:
            # Very small images are usually decorative
            if img.width < 100 and img.height < 100:
                scores['decorative'] += 0.25
            # Very large images (likely backgrounds)
            elif img.width > 1200 or img.height > 1200:
                scores['decorative'] += 0.15
            # Medium-sized images are usually content
            elif 200 <= img.width <= 800 and 200 <= img.height <= 800:
                scores['meaningful'] += 0.15
        
        # Analyze CSS classes
        for cls in img.css_classes:
            cls_lower = cls.lower()
            if any(keyword in cls_lower for keyword in ['icon', 'logo', 'decoration']):
                scores['decorative'] += 0.2
            elif any(keyword in cls_lower for keyword in ['content', 'main', 'feature']):
                scores['meaningful'] += 0.2
        
        # Analyze parent element position
        if img.parent_element:
            if img.parent_element in ['header', 'footer', 'nav', 'aside']:
                scores['decorative'] += 0.15
            elif img.parent_element in ['main', 'article', 'section']:
                scores['meaningful'] += 0.15
        
        # Analyze file extension (rough heuristic)
        if img.file_extension:
            if img.file_extension in ['svg', 'gif']:
                scores['decorative'] += 0.1
            elif img.file_extension in ['png', 'jpg', 'jpeg']:
                # PNG more commonly used for screenshots
                if img.file_extension == 'png':
                    scores['text'] += 0.1
        
        # Normalize scores to 0-1 range
        max_possible = 3.0  # Maximum points possible
        for key in scores:
            scores[key] = min(1.0, scores[key] / max_possible)
        
        return scores

class ImageProcessor:
    """Manages image processing queue and status"""
    
    def __init__(self):
        self.queues = {
            ImageCategory.DECORATIVE: [],
            ImageCategory.TEXT: [],
            ImageCategory.MEANINGFUL: [],
            ImageCategory.UNCERTAIN: []
        }
        self.priority_boost = {
            'homepage': 100,
            'main_content': 50,
            'archive': 10
        }
    
    def add_image(self, img_metadata: ImageMetadata, priority: str = 'main_content'):
        """Add classified image to appropriate queue"""
        # Add priority score based on source page
        priority_score = self.priority_boost.get(priority, 50)
        
        queue = self.queues[img_metadata.classification]
        queue.append((priority_score, img_metadata))
        
        # Sort by priority
        queue.sort(reverse=True, key=lambda x: x[0])
    
    def get_next_to_process(self, category: ImageCategory) -> Optional[ImageMetadata]:
        """Get next image to process from queue"""
        if not self.queues[category]:
            return None
        
        _, img = self.queues[category].pop(0)
        return img
    
    def get_queue_summary(self) -> Dict:
        """Get summary of all queues"""
        return {
            'decorative': len(self.queues[ImageCategory.DECORATIVE]),
            'text': len(self.queues[ImageCategory.TEXT]),
            'meaningful': len(self.queues[ImageCategory.MEANINGFUL]),
            'uncertain': len(self.queues[ImageCategory.UNCERTAIN]),
            'total': sum(len(q) for q in self.queues.values())
        }

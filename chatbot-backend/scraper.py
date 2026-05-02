import logging
import asyncio
from bs4 import BeautifulSoup
import requests
from playwright.async_api import async_playwright
from processor import ContentProcessor
from image_classifier import ImageDiscoverer, ImageClassifier, ImageProcessor

import os

logger = logging.getLogger(__name__)

class Scraper:
    def __init__(self):
        self.processor = ContentProcessor()
        self.image_classifier = ImageClassifier()
        self.image_processor = ImageProcessor()
        # Log browser path for debugging
        browser_path = os.getenv("PLAYWRIGHT_BROWSERS_PATH")
        if browser_path:
            logger.info(f"Playwright browsers path: {browser_path}")
        # Default noise selectors to exclude
        self.exclude_selectors = [
            'nav', 'footer', 'header', 'aside', '.sidebar', 
            '.ads', '.advertisement', '.cookie-notice', 
            'script', 'style', '.social-widgets'
        ]

    def _prune_noise(self, soup):
        """Removes non-essential elements from the BeautifulSoup object."""
        for selector in self.exclude_selectors:
            for element in soup.select(selector):
                element.decompose()
        return soup

    async def scrape_static(self, url: str):
        """Scrapes using requests and BeautifulSoup (Fast)."""
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        try:
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'lxml')
            soup = self._prune_noise(soup)
            
            # Simple heuristic: if we have very few paragraphs, it might be an SPA
            body_text = soup.find('body')
            if not body_text or len(body_text.find_all('p')) < 2:
                logger.warning(f"Static scrape for {url} returned minimal content. Switching to Playwright.")
                return await self.scrape_dynamic(url)
            
            content = self.processor.structure_content(soup)
            # Extract images from the page
            images = self._extract_images(soup, url)
            
            return {
                "content": content,
                "images": images
            }
        except Exception as e:
            logger.error(f"Static scrape failed for {url}: {e}")
            return await self.scrape_dynamic(url) # Fallback to dynamic if error

    async def scrape_dynamic(self, url: str):
        """Scrapes using Playwright (Slow but handles JS)."""
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            try:
                await page.goto(url, wait_until="networkidle", timeout=60000)
                content = await page.content()
                soup = BeautifulSoup(content, 'lxml')
                soup = self._prune_noise(soup)
                structured_content = self.processor.structure_content(soup)
                # Extract images from the page
                images = self._extract_images(soup, url)
                
                return {
                    "content": structured_content,
                    "images": images
                }
            except Exception as e:
                logger.error(f"Dynamic scrape failed for {url}: {e}")
                return None
            finally:
                await browser.close()

    def _extract_images(self, soup: BeautifulSoup, page_url: str) -> list:
        """
        Discover and classify images on the page.
        Returns list of classified image metadata.
        """
        try:
            discoverer = ImageDiscoverer(page_url)
            images = discoverer.discover_images(soup)
            
            # Classify each image
            classified_images = []
            for img in images:
                self.image_classifier.classify(img)
                classified_images.append(img.to_dict())
            
            logger.info(f"Discovered and classified {len(classified_images)} images on {page_url}")
            return classified_images
        
        except Exception as e:
            logger.error(f"Error extracting images from {page_url}: {e}")
            return []

    async def scrape(self, url: str, force_dynamic=False):
        """Main entry point for scraping a URL."""
        if force_dynamic:
            return await self.scrape_dynamic(url)
        return await self.scrape_static(url)

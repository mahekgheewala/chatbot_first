import requests
import hashlib
import logging
from datetime import datetime
from lxml import etree
from sqlalchemy.orm import Session
from database import PageMetadata

logger = logging.getLogger(__name__)

class ChangeDetector:
    def __init__(self, db: Session):
        self.db = db

    def fetch_sitemap(self, url: str):
        """Fetches and parses a sitemap or sitemap index."""
        try:
            if url.startswith("file://"):
                path = url.replace("file://", "")
                with open(path, "rb") as f:
                    content = f.read()
            else:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                content = response.content
            return etree.fromstring(content)
        except Exception as e:
            logger.error(f"Failed to fetch sitemap {url}: {e}")
            return None

    def get_urls_from_sitemap(self, sitemap_url: str):
        """Recursively extracts URLs and lastmod dates from sitemaps."""
        root = self.fetch_sitemap(sitemap_url)
        if root is None:
            return {}

        urls = {}
        # Namespace handling
        ns = {"ns": "http://www.sitemaps.org/schemas/sitemap/0.9"}

        # Check if it's a sitemap index
        sitemaps = root.xpath("//ns:sitemap", namespaces=ns)
        if sitemaps:
            for sm in sitemaps:
                loc = sm.xpath("ns:loc/text()", namespaces=ns)
                if loc:
                    urls.update(self.get_urls_from_sitemap(loc[0]))
        else:
            # It's a regular sitemap
            url_nodes = root.xpath("//ns:url", namespaces=ns)
            for node in url_nodes:
                loc = node.xpath("ns:loc/text()", namespaces=ns)
                lastmod = node.xpath("ns:lastmod/text()", namespaces=ns)
                if loc:
                    urls[loc[0]] = lastmod[0] if lastmod else None
        
        return urls

    def calculate_content_hash(self, url: str):
        """Fetches page content and calculates SHA-256 hash."""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            # Simple hash of text content
            return hashlib.sha256(response.content).hexdigest()
        except Exception as e:
            logger.error(f"Failed to calculate hash for {url}: {e}")
            return None

    def run_check(self, sitemap_url: str):
        """Main check cycle."""
        logger.info(f"Starting change detection check for {sitemap_url}")
        sitemap_urls = self.get_urls_from_sitemap(sitemap_url)
        
        new_count = 0
        changed_count = 0
        archived_count = 0

        # Track existing URLs in DB to detect deletions and avoid duplicates
        existing_pages = self.db.query(PageMetadata).all()
        existing_urls = {p.url: p for p in existing_pages}

        # Check for new or modified pages
        for url, lastmod in sitemap_urls.items():
            page = existing_urls.get(url)
            
            if not page:
                # New Page
                new_page = PageMetadata(
                    url=url,
                    last_modified=lastmod,
                    last_checked=datetime.utcnow(),
                    status="active"
                )
                self.db.add(new_page)
                new_count += 1
                logger.info(f"New page detected: {url}")
            else:
                # Existing Page - check for changes
                changed = False
                if lastmod and page.last_modified != lastmod:
                    changed = True
                    logger.info(f"Page modified (sitemap): {url}")
                else:
                    # Optional: Backup hash verification
                    current_hash = self.calculate_content_hash(url)
                    if current_hash and page.content_hash != current_hash:
                        changed = True
                        page.content_hash = current_hash
                        logger.info(f"Page modified (hash): {url}")
                
                if changed:
                    page.last_modified = lastmod
                    page.status = "changed"
                    changed_count += 1
                
                page.last_checked = datetime.utcnow()
                # Remove from existing_urls tracker so only deleted ones remain
                existing_urls.pop(url, None)

        # Mark remaining URLs as archived
        for url, page in existing_urls.items():
            page.status = "archived"
            archived_count += 1
            logger.info(f"Page archived (not in sitemap): {url}")

        self.db.commit()
        logger.info(f"Check complete. New: {new_count}, Changed: {changed_count}, Archived: {archived_count}")
        return {"new": new_count, "changed": changed_count, "archived": archived_count}

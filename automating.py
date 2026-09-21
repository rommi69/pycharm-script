import typing
import time
from pathlib import Path

typing.Any = typing.Any
import builtins; builtins.Any = typing.Any
from playwright.sync_api import sync_playwright, TimeoutError


output_path = Path("C:/Users/mrumm/Downloads/links_data_extracted_files.jpg")
with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page()
    success = False
    attempts = 0
    tries = 3
    while attempts < tries and success is False:
        attempts += 1
        try:
            page.goto("https://demoqa.com/", timeout = 10000)
            success = True
        except TimeoutError:
            if attempts < tries:
                print("refreshing another attempt")
            else:
                print("reached the max tries ")

    looping = [page.get_by_role("heading", name="Forms"),
     page.get_by_role("heading", name="Alerts, Frame & Windows"),
     page.get_by_role("heading", name="Widgets"),
     page.get_by_role("heading", name="Interactions"),
     page.get_by_role("heading", name="Book Store Application")]

    for getting in looping:
        getting.click()
        all_links = page.locator("a").all()

        urls_to_visit = []
        for link in all_links:
            href_obj = link.get_attribute("href")
            url_visited = f"https://demoqa.com/{href_obj}"
            urls_to_visit.append(url_visited)
            page.goto(url_visited, timeout = 20000)
            time.sleep(2)
            page.go_back()
            print(f"(visited successfully)")

        try:
            print("\n🔄 Returning to main dashboard...")
            page.goto("https://demoqa.com/", timeout=10000)
        except Exception as e:
            # If a background ad script interrupts us, wait 1 second and retry cleanly
            print("⚠️ Navigation clashed with a background website script. Retrying home redirect...")
            page.wait_for_timeout(1500)
            page.goto("https://demoqa.com/", timeout=10000)
        interrupting_again = input("\nPress enter to continue to the next category...")

    close_browser = input("Press enter to close the browser...")
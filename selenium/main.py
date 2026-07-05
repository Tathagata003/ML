from selenium import webdriver
from selenium.webdriver.chrome.options import Options

chrome_driver_path = "D:\development\chromedriver.exe"
options = Options()
options.add_experimental_option("detach", True)
driver = webdriver.Chrome(chrome_driver_path, options=options)


def browser_function():
    try:
        driver.get("https://www.amazon.in/OnePlus-Nord-Lite-128GB-Storage/dp/B09WQYFLRX?ref_=Oct_d_otopr_d_1805560031&pd_rd_w=ma4xm&content-id=amzn1.sym.f5d0d3e7-fe8a-4766-96ee-1c39e69d20b3&pf_rd_p=f5d0d3e7-fe8a-4766-96ee-1c39e69d20b3&pf_rd_r=YQCBMBNGXNGEF8XQWGPG&pd_rd_wg=zKbyo&pd_rd_r=44944ce0-9eef-486e-b6a4-e4c17009f725&pd_rd_i=B09WQYFLRX&th=1")

    except DeprecationWarning:
        pass


def print_price():
    price = driver.find_element(by="By.CLASS_NAME", value="a-offscreen")
    print(price)


browser_function()
print_price()
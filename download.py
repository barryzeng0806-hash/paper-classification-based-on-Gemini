import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import requests
import time
import os
import re
# ================= 配置区 =================
# 1. 填入你申请的 API Key
API_KEY = "1a4993e9cabe9cca4edc59cf5ef93e55"

# 2. 设置你的检索词
# 2. 设置你的检索词 (使用 Scopus 语法)
SEARCH_QUERY = 'ALL("pinn") AND SRCTITLE("Computer Methods in Applied Mechanics and Engineering")'

# 3. 设置要下载的文章数量（建议先少量测试）
MAX_RESULTS = 500

# 4. PDF 文件的保存路径
SAVE_FOLDER = "./PINN_PDF_Papers"
# =========================================

def create_folder():
    if not os.path.exists(SAVE_FOLDER):
        os.makedirs(SAVE_FOLDER)
        print(f"已创建保存文件夹: {SAVE_FOLDER}")

def get_dois_from_file(filepath):
    """从本地 doilist 文件中读取并提取纯净的 DOI"""
    print(f"正在读取并清洗 {filepath} ...")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
            # 使用正则精准匹配 "10.1016/..."，自动过滤掉多余的 https 网址
            dois = re.findall(r'(10\.1016/[^\'"]+)', content)
            
        # 去重处理，防止同一篇文章下两遍
        dois = list(set(dois))
        print(f"✅ 成功提取到 {len(dois)} 个纯净的 DOI！\n")
        return dois
    except FileNotFoundError:
        print(f"❌ 找不到文件 {filepath}，请确保它和代码在同一个文件夹！")
        return []

def download_pdf(doi):
    """第二阶段：通过 DOI 获取 PDF 全文"""
    url = f"https://api.elsevier.com/content/article/doi/{doi}"

    headers = {
        "X-ELS-APIKey": API_KEY,
        "Accept": "application/pdf",
    }

    try:
        response = requests.get(
            url, 
            headers=headers, 
            verify=False, 
            proxies={"http": None, "https": None}
        )
        if response.status_code == 200:
            content_type = response.headers.get("Content-Type", "").lower()
            is_pdf = ("pdf" in content_type) or response.content[:4] == b"%PDF"
            if not is_pdf:
                print(f"下载失败: 返回内容不是 PDF (Content-Type: {content_type or 'unknown'}) - {doi}")
                return
            
            # 因为没有 title，我们直接把 DOI 里的斜杠换成下划线作为文件名
            safe_filename = doi.replace("/", "_") + ".pdf"
            filename = os.path.join(SAVE_FOLDER, safe_filename)

            # 以二进制写入 PDF
            with open(filename, "wb") as f:
                f.write(response.content)
            print(f"✅ 成功下载 PDF: {doi}")
        else:
            print(f"❌ 下载失败 (HTTP {response.status_code}): {doi}")

    except Exception as e:
        print(f"❌ 下载请求出错: {e}")

if __name__ == "__main__":
    create_folder()

    # 1. 从你的 txt 文件中读取并清洗 DOI 列表
    paper_list = get_dois_from_file("doilist.txt")

    # 2. 遍历下载全文
    if paper_list:
        print("开始批量下载 PDF 全文...")
        for i, doi in enumerate(paper_list):
            # 打印当前进度，例如 [1/280]
            print(f"[{i+1}/{len(paper_list)}]", end=" ")
            
            download_pdf(doi)
            
            # Elsevier API 调用频率限制，休眠保护接口
            time.sleep(1.5)

        print("\n🎉 下载任务全部完成，请去文件夹查看 PDF 文件。")
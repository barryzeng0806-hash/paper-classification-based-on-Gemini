# 将这里的 'sciencedirect.ris' 替换为你实际下载的 ris 文件名
ris_file_path = '2025(1-100).ris' 

dois = []
with open(ris_file_path, 'r', encoding='utf-8') as f:
    for line in f:
        # RIS 文件中，DOI 通常记录在 DO 标签下
        if line.startswith('DO  - '):
            # 提取 DOI 并去掉两端的空格和换行符
            doi = line.replace('DO  - ', '').strip()
            dois.append(doi)

# 去除可能重复的 DOI
dois = list(set(dois))

print("复制下面生成的列表，粘贴到你的爬虫代码中：\n")
print("doi_list =", dois)
print(f"\n成功提取了 {len(dois)} 个不重复的 DOI！")
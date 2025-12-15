import json
import pandas as pd

# 1. 您的JSON数据
json_data_string = """
{
    "Pets_and_Animals": 5787,
    "Books_and_Literature": 4082,
    "Science": 8788,
    "Law_and_Government": 3863,
    "People_and_Society": 18614,
    "Food_and_Drink": 1957,
    "Sports": 4294,
    "Hobbies_and_Leisure": 1036,
    "News": 10438,
    "Arts_and_Entertainment": 12081,
    "Travel_and_Transportation": 6429,
    "Sensitive_Subjects": 4913,
    "Business_and_Industrial": 1927,
    "Jobs_and_Education": 3326,
    "Autos_and_Vehicles": 1268,
    "Home_and_Garden": 883,
    "Finance": 500,
    "Health": 5308,
    "Real_Estate": 256,
    "Beauty_and_Fitness": 212,
    "Computers_and_Electronics": 2014,
    "Games": 1137,
    "Internet_and_Telecom": 573,
    "Shopping": 248,
    "Adult": 43,
    "Online_Communities": 23
}
"""

# 将JSON字符串解析为Python字典
data_dict = json.loads(json_data_string)

# 2. 将字典转换为pandas DataFrame
# 我们希望键作为一列（例如 "Category"），值作为另一列（例如 "Count"）
# data_dict.items() 会返回一个 (key, value) 对的列表
df = pd.DataFrame(list(data_dict.items()), columns=['Category', 'Count'])

# 3. 将DataFrame保存为Excel文件
excel_filename = "categories_data.xlsx"
df.to_excel(excel_filename, index=False) # index=False 避免将DataFrame的索引写入Excel

print(f"数据已成功保存到文件: {excel_filename}")
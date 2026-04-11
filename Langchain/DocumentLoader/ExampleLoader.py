from langchain_community.document_loaders import TextLoader

loader=TextLoader("Cricket_Report.txt",encoding="utf-8")

docs=loader.load()

print(type(docs))

print(docs[0].metadata)


from langchain_community.document_loaders import PyPDFLoader
loader=PyPDFLoader("Machine_learning.pdf")

docs=loader.load()

print(len(docs))
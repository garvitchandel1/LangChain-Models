from langchain_text_splitters import RecursiveCharacterTextSplitter,Language

text="""
# Class Definition
# Below is a basic Python class called `Car`.
# It has:
# - An initializer (__init__)
# - A method (display_info)
# - Attributes for each object

class Car:
    def __init__(self, brand, model):
        self.brand = brand
        self.model = model
    
    def display_info(self):
        print(f"This car is a {self.brand} {self.model}.")


# Creating two objects of the Car class
car1 = Car("Toyota", "Corolla")
car2 = Car("Tesla", "Model 3")

# Calling the method
car1.display_info()
car2.display_info()

# Expected Output:
# This car is a Toyota Corolla.
# This car is a Tesla Model 3.
"""

splitter=RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300,
    chunk_overlap=0
)

chunks=splitter.split_text(text)
print(len(chunks))
print(chunks[0])

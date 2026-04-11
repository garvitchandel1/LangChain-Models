from pydantic import BaseModel,EmailStr,Field
from typing import Optional

class Student(BaseModel):
    name: str
    age: Optional[int]=None
    email: EmailStr
    cgpa: float=Field(gt=0,lt=10,description="CGPA must be between 0 and 10")

new_student={'name':'John Doe','age':'32','email' : 'abc@example.com','cgpa':1} #will automatically convert age to int

student=Student(**new_student)
student_dict=dict(student)
student_json=student.model_dump_json()
print(student_dict)

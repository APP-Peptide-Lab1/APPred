from Bio import SeqIO
import random

input_file = "positive_original.fasta"
train_file = "positive_train_80.fasta"
test_file = "positive_test_20.fasta"

random.seed(42)  # Reproducible random split

records = list(SeqIO.parse(input_file, "fasta"))
random.shuffle(records)

split_index = int(len(records) * 0.80)

train_records = records[:split_index]
test_records = records[split_index:]

SeqIO.write(train_records, train_file, "fasta")
SeqIO.write(test_records, test_file, "fasta")

print(f"Total peptides: {len(records)}")
print(f"Training peptides (80%): {len(train_records)}")
print(f"Testing peptides (20%): {len(test_records)}")
print(f"Training file: {train_file}")
print(f"Testing file: {test_file}")


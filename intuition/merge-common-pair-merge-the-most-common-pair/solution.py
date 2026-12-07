from collections import Counter

def merge_once(tokens):
    # tokens: a list of symbols, like ["h", "u", "g", "_", "p", "u", "g"]
    # glue ONE kind of neighbour pair into a new symbol, everywhere it fits
    # return the new list of symbols
    pair_frequencies = Counter()
    i = 0
    while i < len(tokens) - 1:
        if tokens[i] != "_" and tokens[i+1] != "_":
            pair = (tokens[i], tokens[i+1])
            pair_frequencies[pair] += 1
            # If we match two identical tokens (e.g., 'z', 'z'), we advance by 2
            # to count them non-overlappingly, mimicking the merge behavior.
            if tokens[i] == tokens[i+1]:
                i += 2
                continue
        i += 1

    if not pair_frequencies:
        print("No valid pairs to merge.")
        return tokens
    most_frequent_pair, _ = pair_frequencies.most_common(1)[0]

    pair_to_merge = most_frequent_pair
    new_tokens = []
    i = 0
    while i < len(tokens):
        # Check if the current and next tokens match the pair to merge
        if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == pair_to_merge:
            new_tokens.append(tokens[i] + tokens[i+1])
            i += 2  # Skip both merged tokens
        else:
            new_tokens.append(tokens[i])
            i += 1
    return new_tokens
    


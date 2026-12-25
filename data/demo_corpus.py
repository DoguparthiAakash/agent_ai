'''Sample multi-language code snippets used as a demo corpus.
Replace/extend these with a large corpus of real source files for real training.'''

def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)


def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


class Stack:
    def __init__(self):
        self.items = []

    def push(self, item):
        self.items.append(item)

    def pop(self):
        if not self.items:
            raise IndexError("pop from empty stack")
        return self.items.pop()

    def is_empty(self):
        return len(self.items) == 0


def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


# --- JavaScript ---
function quicksort(arr) {
    if (arr.length <= 1) return arr;
    const pivot = arr[arr.length >> 1];
    const left = [], mid = [], right = [];
    for (const x of arr) {
        if (x < pivot) left.push(x);
        else if (x > pivot) right.push(x);
        else mid.push(x);
    }
    return [...quicksort(left), ...mid, ...quicksort(right)];
}

const debounce = (fn, ms) => {
    let t;
    return (...args) => {
        clearTimeout(t);
        t = setTimeout(() => fn(...args), ms);
    };
};

// --- Go ---
package main

import "fmt"

func main() {
    sum := 0
    for i := 1; i <= 100; i++ {
        sum += i
    }
    fmt.Println("sum:", sum)
}

// --- SQL ---
SELECT u.name, COUNT(o.id) AS order_count
FROM users u
LEFT JOIN orders o ON o.user_id = u.id
WHERE u.created_at >= '2024-01-01'
GROUP BY u.name
ORDER BY order_count DESC
LIMIT 10;

# --- Rust ---
fn main() {
    let numbers: Vec<i32> = (1..=10).collect();
    let total: i32 = numbers.iter().sum();
    println!("total = {}", total);
}

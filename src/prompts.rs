/// Prompts the optimize step routes, one trace each: a mix of the work a
/// local model gets (code, chat, writing, several languages), since the
/// plan keeps the experts these route to most in memory.
pub const PROMPTS: &[&str] = &[
    "Write a Python function that parses a CSV file and returns the average of each numeric column.",
    "Explain the difference between a mutex and a semaphore with a short example in C.",
    "Refactor this JavaScript to use async/await: fetch(url).then(r => r.json()).then(d => console.log(d)).catch(e => console.error(e));",
    "Write a SQL query that lists the ten customers with the highest total order value in 2025.",
    "Write a Rust function that reverses the words of a sentence without allocating more than once.",
    "Why does this Java code throw a NullPointerException? String s = map.get(key); return s.length();",
    "Write a bash script that backs up a folder to a dated tar.gz archive and keeps the last seven.",
    "Implement binary search in TypeScript and add three unit tests for it.",
    "Write a short, friendly email asking a colleague to review a pull request by Friday.",
    "Summarize the main causes of the French Revolution in five bullet points.",
    "Give me a weekly training plan for a beginner who wants to run 10 km.",
    "What are the pros and cons of renting versus buying a flat in a large city?",
    "Write a product description for a waterproof hiking backpack with 30 litres of space.",
    "Translate into English: Wir freuen uns, Ihnen mitteilen zu können, dass Ihre Bestellung versandt wurde.",
    "Schreibe eine kurze Geschichte über einen Roboter, der zum ersten Mal Schnee sieht.",
    "Erkläre in einfachen Worten, wie eine Wärmepumpe funktioniert.",
    "Explique en quelques phrases pourquoi le ciel est bleu.",
    "A train leaves at 9:40 and arrives at 13:15. How long is the trip? Show the steps.",
    "Solve for x: 3x + 7 = 2x - 5, and explain each step.",
    "Return a JSON object with the fields name, email and age for three made-up users.",
    "List five ideas for a birthday party for a ten-year-old who loves dinosaurs.",
    "Explain what a neural network is to a twelve-year-old.",
    "Write a haiku about a quiet morning by the sea.",
    "Compare PostgreSQL and SQLite for a small web application in a short table.",
];

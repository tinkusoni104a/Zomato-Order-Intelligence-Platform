!!!Capstone Project : Zomato Order Inetelligence Platform!!!



python .\data\generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

## Data files

All files are in `data/` and are produced by `data/generator/generate_data.py` (seed 2026).

| File | Columns and meaning |
|---|---|
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier<br>`customer_id` joins to `customers.csv`<br>`restaurant_id` joins to `restaurants.csv`<br>`order_ts` order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`)<br>`city` with inconsistent case, stray spaces and the spelling "Bangalore"<br>`items` number of items<br>`order_value_inr` basket value in Indian Rupees, some rows stored as text such as `INR 1,240`<br>`distance_km` restaurant-to-customer distance<br>`prep_time_min` kitchen preparation time<br>`rider_load` orders already assigned to the rider<br>`weather` (`clear`, `rain`, `heavy_rain`, or the text `NA`)<br>`payment_mode`<br>`promo_used` (0/1)<br>`delivery_time_min` target of Part B, Stage 1 (ETA)<br>`cancelled` (0/1) target of Part B, Stage 2 (cancellation risk)<br>`refund_issued` (0/1) recorded after the order outcome |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3) |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C) |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is not the `customer_id` of `customers.csv` |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`) |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each |
| `anomaly_truth.csv` | `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C |
-- Insert into an empty copy of the project's SQLite ecommerce schema.
INSERT INTO customers (customer_id, name) VALUES (1, '评测客户');
INSERT INTO products (product_id, name, category, price, cost) VALUES
    (1, '常售商品', '样例', 100, 20),
    (2, '旧款商品', '样例', 200, 100),
    (3, '新款商品', '样例', 160, 40);

INSERT INTO orders (order_id, customer_id, order_date, status, channel) VALUES
    (1, 1, '2023-01-01', '已完成', '线上'),
    (2, 1, '2023-12-31', '已完成', '门店'),
    (3, 1, '2024-01-01', '已完成', '线上'),
    (4, 1, '2024-12-31', '已完成', '门店'),
    (5, 1, '2024-12-31', '已取消', '线上'),
    (6, 1, '2025-01-01', '已完成', '线上');

INSERT INTO order_items (order_item_id, order_id, product_id, quantity, unit_price) VALUES
    (1, 1, 1, 4, 70),
    (2, 2, 2, 1, 200),
    (3, 3, 1, 1, 100),
    (4, 3, 1, 9, 50),
    (5, 3, 3, 2, 80),
    (6, 4, 3, 1, 160),
    (7, 5, 1, 1, 10000),
    (8, 6, 1, 1, 9000);

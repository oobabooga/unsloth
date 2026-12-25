"""Long files that are no Python module, one request each. The files are looked at afterwards."""
def T(file, prompt): return dict(file=file, prompt=prompt, checks={}, ref="")
C = "load_items, save_items, add_item, remove_item, find_item, update_quantity, set_price, list_items, sort_by_name, sort_by_price, total_value, low_stock, import_csv, export_csv, parse_command, print_help, run_command, main"
S = "log, die, require_tools, load_config, check_disk_space, create_archive, encrypt_archive, copy_to_target, verify_checksum, rotate_backups, dump_database, restore_archive, list_backups, send_report, parse_arguments, print_usage, clean_up, main"
D = "users, addresses, categories, products, product_images, warehouses, stock, suppliers, purchase_orders, purchase_order_lines, carts, cart_lines, orders, order_lines, payments, shipments, returns, reviews, coupons, audit_log"
TASKS = {
    "c": T("inventory.c", f"Create inventory.c: an inventory manager for the command line in C11, without other libraries than the standard one. It needs these functions, each complete and with a short comment: {C}. Put everything in this one file."),
    "shell": T("backup.sh", f"Create backup.sh: a backup script in bash. It needs these functions, each complete, with checks of its arguments and a short comment: {S}. Put everything in this one file."),
    "sql": T("shop.sql", f"Create shop.sql: the SQLite schema of an online shop. It needs these tables, each with all sensible columns, checks and foreign keys: {D}. Add indexes and three rows of sample data for each table. Put everything in this one file."),
    "html": T("garden.html", "Create garden.html: a page about growing vegetables, with a header, a navigation, a section for each of twelve vegetables (sowing, care, harvest, storage), a calendar table, a list of questions and answers and a footer. Put everything in this one file."),
    "css": T("site.css", "Create site.css: a complete style sheet for a web shop: variables, reset, typography, grid, header, navigation, buttons, forms, cards, tables, dialogs, badges, alerts, footer, a dark theme and rules for phones and tablets. Put everything in this one file."),
}
def score(task, where):
    import os
    p = os.path.join(where, TASKS[task]["file"]); there = os.path.exists(p)
    return dict(right=int(there), there=os.path.getsize(p) if there else 0, of=1, wrong=[])
